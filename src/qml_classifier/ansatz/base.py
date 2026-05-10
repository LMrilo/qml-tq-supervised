"""Abstract base class defining the contract all ansätze must satisfy."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from qml_classifier._typing import ArrayLike


class BaseAnsatz(ABC):
    """Contract for variational ansätze in the VQC.

    An ansatz is a parameterised quantum circuit applied after the encoding
    layer. Its parameters are the optimisation variables; the encoding inputs
    are not. Every concrete ansatz must:

    - Apply its gates inside a PennyLane QNode context (``apply``).
    - Report how many trainable parameters it has (``n_params``).
    - Return a properly shaped initialisation array (``init_params``).

    Note on ``n_layers`` in the signature:
        Unlike ``BaseEncoding.n_params``, which omits ``n_layers`` (encodings
        are applied once per sample, depth is meaningless), ``BaseAnsatz``
        includes ``n_layers`` throughout: depth is the primary knob for
        controlling expressibility vs. barren-plateau risk in the ansatz.
    """

    @abstractmethod
    def apply(self, params: ArrayLike, wires: Sequence[int]) -> None:
        """Apply the ansatz to the current quantum circuit.

        Must be called inside a PennyLane QNode context. Mutates the circuit
        by adding parameterised gates; returns nothing.

        Args:
            params: Array of trainable parameters. Shape is ansatz-specific
                and must match the output of ``init_params``.
            wires: Sequence of wire indices on which the ansatz acts.
        """

    @abstractmethod
    def n_params(self, n_qubits: int, n_layers: int) -> int:
        """Total number of trainable parameters.

        Used by the VQC to allocate the parameter vector and to document
        the parameter count for the classical-baseline comparison.

        Args:
            n_qubits: Number of qubits (= number of wires).
            n_layers: Number of ansatz repetitions.

        Returns:
            Count of scalar trainable parameters.
        """

    @abstractmethod
    def init_params(self, n_qubits: int, n_layers: int, seed: int = 0) -> np.ndarray:
        """Return an initial parameter array drawn from the ansatz's preferred distribution.

        **Initialisation strategy — N(0, 0.01):**
        Parameters are drawn from a zero-mean Gaussian with std=0.01,
        following the warm-start near identity strategy of Grant et al. 2019
        ("An initialization strategy for addressing barren plateaus in
        parametrized quantum circuits"). This keeps all rotations near the
        identity at initialisation, so the circuit begins close to |0⟩^n
        with small perturbations and gradients that are non-zero from epoch 1.

        σ=0.01 is a conservative choice. For our shallow circuits (L=1,
        n=4–7), barren-plateau risk is negligible even at Uniform[-π, π]
        init — McClean et al. 2018 showed the exponential gradient decay for
        poly(n)-depth circuits, which does not apply here. σ=0.1 is a
        defensible alternative that sacrifices some initial gradient
        predictability for more initial expressivity. We use 0.01 to
        guarantee gradient health from epoch 1 without needing to rely on
        the shallow-circuit argument in every experiment.

        Args:
            n_qubits: Number of qubits.
            n_layers: Number of ansatz layers.
            seed: RNG seed for reproducibility.

        Returns:
            np.ndarray of shape specific to the concrete ansatz, dtype float64.
        """
