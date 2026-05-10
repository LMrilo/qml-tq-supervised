"""Classical neural-network baseline — sized to parameter-match the VQC."""

import numpy as np
import torch
from sklearn.exceptions import NotFittedError

from qml_classifier.models.base import BaseClassifier
from qml_classifier.utils.seeding import seed_everything


class ClassicalNN(BaseClassifier):
    """Feed-forward neural network: ``Linear → ReLU → Linear → Sigmoid``.

    The architecture is intentionally minimal so that ``hidden_dim`` is the
    single knob used to parameter-match against the VQC. Total parameter
    count is ``n_features * hidden_dim + 2*hidden_dim + 1``.

    For example, to match HEA 4-qubit L=1 (8 params): ``hidden_dim=1`` gives
    ``4*1 + 2*1 + 1 = 7`` params (within ±1 of the VQC). ``hidden_dim=2``
    gives 13 params. The exact match is handled by the experiment YAML
    config; this class just exposes the knob.

    Training: full-batch Adam on BCE loss. ReLU + sigmoid output. The
    parameter-matching philosophy (decision_log §7) is what the report uses
    to argue the comparison is honest.

    State management: ``self._state_dict`` (a dict of torch tensors) is
    picklable. The torch module is rebuilt at predict time from the stored
    state dict.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int,
        n_epochs: int = 200,
        lr: float = 0.01,
        seed: int = 0,
    ) -> None:
        """Configure a classical NN.

        Args:
            n_features: Input dimensionality.
            hidden_dim: Width of the single hidden layer.
            n_epochs: Number of full-batch training epochs.
            lr: Adam learning rate.
            seed: RNG seed.

        Raises:
            ValueError: On non-positive args or negative seed.
        """
        if n_features < 1:
            raise ValueError(f"n_features must be >= 1, got {n_features}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if n_epochs < 1:
            raise ValueError(f"n_epochs must be >= 1, got {n_epochs}")
        if lr <= 0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")

        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.n_epochs = n_epochs
        self.lr = lr
        self.seed = seed

        self._state_dict: dict[str, torch.Tensor] | None = None

    def _build_model(self) -> torch.nn.Sequential:
        """Construct a fresh ``Linear → ReLU → Linear → Sigmoid`` module.

        Caller is responsible for seeding torch RNG before calling this if
        deterministic init is needed.
        """
        return torch.nn.Sequential(
            torch.nn.Linear(self.n_features, self.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim, 1),
            torch.nn.Sigmoid(),
        )

    def n_params(self) -> int:
        """Total trainable parameter count."""
        return self.n_features * self.hidden_dim + 2 * self.hidden_dim + 1

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicalNN":
        seed_everything(self.seed)
        model = self._build_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = torch.nn.BCELoss()

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

        model.train()
        for _ in range(self.n_epochs):
            optimizer.zero_grad()
            p = model(X_t)
            loss = loss_fn(p, y_t)
            loss.backward()
            optimizer.step()

        self._state_dict = {k: v.clone() for k, v in model.state_dict().items()}
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._state_dict is None:
            raise NotFittedError(
                "ClassicalNN has not been fitted; call fit(X, y) first."
            )
        model = self._build_model()
        model.load_state_dict(self._state_dict)
        model.eval()

        X_t = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            p_malignant = model(X_t).numpy().squeeze(-1)

        p_malignant = np.clip(p_malignant, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - p_malignant, p_malignant])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def is_fitted(self) -> bool:
        return self._state_dict is not None
