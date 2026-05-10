"""Abstract base class defining the contract all ansätze must satisfy."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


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
    def apply(self, params: np.ndarray, wires: Sequence[int]) -> None:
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
        Parameters are drawn from a zero-mean Gaussian with std=0.01. This
        keeps all rotations near the identity at initialisation, so the
        initial circuit state is close to |0⟩^n with small perturbations.

        *Why not Uniform[-π, π]:*
        Uniform initialisation produces states close to Haar-random. For an
        n-qubit circuit, Haar-random states have gradient variance ∝ 1/4^n
        (exponentially vanishing) — the barren-plateau regime. With our
        shallow 4–7-qubit circuits the risk is modest, but there is no
        upside to a wider distribution.

        *Why 0.01 and not 0.1 or smaller:*
        0.01 rad gives non-zero but small initial rotations: gradients of
        ⟨Z⟩ are O(σ), so a 4-qubit HEA L=1 starts with gradient magnitudes
        ~0.01–0.04, well above float64 precision. Smaller σ (e.g. 1e-4)
        would make gradients hard to distinguish from numerical noise;
        larger σ (e.g. 0.1–1.0) starts approaching the barren-plateau risk.

        Args:
            n_qubits: Number of qubits.
            n_layers: Number of ansatz layers.
            seed: RNG seed for reproducibility.

        Returns:
            np.ndarray of shape specific to the concrete ansatz, dtype float64.
        """
