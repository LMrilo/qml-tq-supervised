"""Variational Quantum Classifier — composes encoding + ansatz into a trainable model."""

import numpy as np
import pennylane as qml
import torch
from sklearn.exceptions import NotFittedError

from qml_classifier.ansatz.base import BaseAnsatz
from qml_classifier.encoding.base import BaseEncoding
from qml_classifier.models.base import BaseClassifier
from qml_classifier.utils.seeding import seed_everything


def _compute_epochs_to_plateau(
    loss_history: list[float],
    window: int = 10,
    threshold: float = 0.01,
) -> int:
    """First epoch index where rolling-window relative loss reduction < threshold.

    Scans ``loss_history`` with a look-back window of ``window`` epochs.
    Returns ``len(loss_history)`` (== n_epochs) when the loss never plateaus —
    signals that training was still improving at the end and may benefit from
    more epochs.

    Args:
        loss_history: Per-epoch loss values.
        window: Look-back window in epochs.
        threshold: Minimum fractional improvement to NOT count as plateau
            (0.01 = 1%).

    Returns:
        Epoch index (0-based) of the first plateau, or ``len(loss_history)``
        if no plateau is detected.
    """
    for i in range(window, len(loss_history)):
        start = loss_history[i - window]
        if start > 1e-10:
            rel_reduction = (start - loss_history[i]) / start
            if rel_reduction < threshold:
                return i
    return len(loss_history)


class VQC(BaseClassifier):
    """Variational Quantum Classifier.

    Composes a stateless encoding instance and a stateless ansatz instance
    into a trainable PyTorch-backed quantum classifier::

        |0⟩^n → encoding(x) → ansatz(weights) → ⟨Z₀⟩ → (1−⟨Z₀⟩)/2 = P(malignant)

    Training: full-batch Adam on BCE loss. Gradients via parameter-shift
    through PennyLane's torch interface. Local measurement on wire 0 keeps
    barren-plateau risk low (decision_log §7).

    **Probability mapping — (1 − ⟨Z⟩) / 2:**
    The QNode returns ⟨Z₀⟩ ∈ [−1, +1]. With y=1 mapped to qubit state |1⟩,
    we have ⟨Z⟩=−1 ↔ p=1 and ⟨Z⟩=+1 ↔ p=0, i.e. ``p = (1 − ⟨Z⟩)/2``. This
    linear rescale has no free parameters, produces exact [0, 1] probabilities,
    and preserves the AUC-ROC ordering of ⟨Z⟩. Sigmoid alternatives compress
    [−1, +1] into [0.27, 0.73], degrading both calibration and ranking.

    **Inputs vs weights — differentiability:**
    The QNode signature is ``circuit(inputs, weights)``. ``weights`` is a
    ``torch.nn.Parameter`` (requires_grad=True) — PennyLane computes
    parameter-shift gradients through it. ``inputs`` is a plain
    ``torch.tensor`` with no requires_grad — PennyLane treats it as data.
    The encoding's ``float(x)`` casts further detach any accidental autograd
    tracking. This is the canonical PennyLane-torch pattern for VQCs.

    **State management — picklability:**
    The fitted state is a single numpy array (``self._weights``). The QNode
    is built fresh inside ``fit`` and ``predict_proba`` and never stored.
    This guarantees picklability across all PennyLane versions (closures
    are not always picklable). The cost is a small QNode-construction
    overhead per inference call, which is negligible vs. circuit evaluation.

    Reproducibility: ``seed_everything(seed)`` resets all RNG state at the
    top of ``fit``. Identical (X, y, seed, hyperparameters) → identical
    weights and predictions.
    """

    def __init__(
        self,
        encoding: BaseEncoding,
        ansatz: BaseAnsatz,
        n_qubits: int,
        n_layers: int,
        n_epochs: int = 200,
        lr: float = 0.01,
        seed: int = 0,
    ) -> None:
        """Configure a VQC.

        Args:
            encoding: A stateless ``BaseEncoding`` instance.
            ansatz: A stateless ``BaseAnsatz`` instance.
            n_qubits: Number of qubits (= number of input features after PCA).
            n_layers: Number of ansatz layers.
            n_epochs: Number of full-batch training epochs.
            lr: Adam learning rate.
            seed: RNG seed.

        Raises:
            ValueError: On non-positive n_qubits/n_layers/n_epochs/lr or
                negative seed.
        """
        if n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if n_epochs < 1:
            raise ValueError(f"n_epochs must be >= 1, got {n_epochs}")
        if lr <= 0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")

        self.encoding = encoding
        self.ansatz = ansatz
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_epochs = n_epochs
        self.lr = lr
        self.seed = seed

        self._weights: np.ndarray | None = None
        # Training diagnostics — populated by fit(); None until then
        self._train_loss_history: list[float] | None = None
        self._final_gradient_norm: float | None = None
        self._epochs_to_plateau: int | None = None

    def _make_qnode(self) -> qml.QNode:
        """Build a fresh QNode. Captures encoding/ansatz/n_qubits in a closure.

        Uses ``lightning.qubit`` (C++ statevector backend) with
        ``diff_method="parameter-shift"``. Lightning is 5–20× faster than
        ``default.qubit`` on the 4–7 qubit circuits we run; parameter-shift
        is preserved for hardware-realistic gradient semantics, even though
        all execution is on a noiseless simulator.

        Returns:
            A torch-interface QNode with parameter-shift gradients.
        """
        dev = qml.device("lightning.qubit", wires=self.n_qubits)
        encoding = self.encoding
        ansatz = self.ansatz
        n_qubits = self.n_qubits

        @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
        def circuit(inputs, weights):
            encoding.apply(inputs, wires=range(n_qubits))
            ansatz.apply(weights, wires=range(n_qubits))
            return qml.expval(qml.PauliZ(n_qubits - 1))

        return circuit

    def n_params(self) -> int:
        """Total trainable parameter count (encoding + ansatz).

        Used by the report's parameter-matching table to size the classical
        baseline.
        """
        return self.encoding.n_params(self.n_qubits) + self.ansatz.n_params(
            self.n_qubits, self.n_layers
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "VQC":
        """Train the VQC on (X, y) with full-batch Adam.

        Args:
            X: Training features in [0, π], shape ``(n_samples, n_qubits)``.
            y: Training labels in {0, 1}, shape ``(n_samples,)``.

        Returns:
            self, with ``_weights`` populated.
        """
        seed_everything(self.seed)
        qnode = self._make_qnode()

        # float32 throughout: lightning.qubit's preferred dtype. Mixing
        # dtypes between the QNode output and BCELoss target raises a
        # silent-cast error in PyTorch.
        init_w = self.ansatz.init_params(self.n_qubits, self.n_layers, seed=self.seed)
        weights = torch.nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
        optimizer = torch.optim.Adam([weights], lr=self.lr)
        loss_fn = torch.nn.BCELoss()

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        loss_history: list[float] = []
        for _ in range(self.n_epochs):
            optimizer.zero_grad()
            z = torch.stack([qnode(X_t[i], weights) for i in range(len(X_t))])
            p = torch.clamp((1.0 - z) / 2.0, 1e-7, 1.0 - 1e-7)
            loss = loss_fn(p, y_t)
            loss.backward()
            optimizer.step()
            loss_history.append(float(loss.item()))

        # weights.grad holds the gradient from the final backward() call
        # (optimizer.step() does not zero gradients)
        self._final_gradient_norm = (
            float(weights.grad.norm().item()) if weights.grad is not None else 0.0
        )
        self._train_loss_history = loss_history
        self._epochs_to_plateau = _compute_epochs_to_plateau(loss_history)
        self._weights = weights.detach().numpy().copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(benign), P(malignant) for each row in X.

        Args:
            X: Features in [0, π], shape ``(n_samples, n_qubits)``.

        Returns:
            np.ndarray of shape ``(n_samples, 2)``.

        Raises:
            NotFittedError: If called before ``fit``.
        """
        if self._weights is None:
            raise NotFittedError("VQC has not been fitted; call fit(X, y) first.")

        qnode = self._make_qnode()
        weights = torch.tensor(self._weights, dtype=torch.float32)
        X_t = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            z_vals = np.array(
                [float(qnode(X_t[i], weights)) for i in range(len(X_t))]
            )

        p_malignant = np.clip((1.0 - z_vals) / 2.0, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - p_malignant, p_malignant])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted labels (threshold predict_proba at 0.5).

        Args:
            X: Features, shape ``(n_samples, n_qubits)``.

        Returns:
            np.ndarray of shape ``(n_samples,)``, dtype int.

        Raises:
            NotFittedError: If called before ``fit``.
        """
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def is_fitted(self) -> bool:
        """True iff ``fit`` has populated weights."""
        return self._weights is not None
