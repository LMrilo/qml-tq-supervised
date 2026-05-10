"""Strongly Entangling Layers ansatz: wraps qml.StronglyEntanglingLayers."""

from collections.abc import Sequence

import numpy as np
import pennylane as qml

from qml_classifier._typing import ArrayLike
from qml_classifier.ansatz.base import BaseAnsatz


class StronglyEntanglingAnsatz(BaseAnsatz):
    """Strongly Entangling Layers (SEL) ansatz.

    Wraps PennyLane's ``qml.StronglyEntanglingLayers`` template. Each layer
    applies a Rot(φ, θ, ω) gate (= Rz(ω) Ry(θ) Rz(φ)) on every qubit,
    followed by a CNOT entangling pattern whose range varies with layer index
    (so deeper circuits use progressively longer-range entanglement; the
    CNOTs themselves carry no trainable parameters).

    **Why wrap the template rather than re-implement from primitives:**
    ``qml.StronglyEntanglingLayers`` is the canonical PennyLane implementation
    of the SEL circuit (Sim et al. 2019, "Expressibility and entangling
    capability of parameterized quantum circuits for hybrid
    quantum-classical algorithms"). Wrapping it keeps the circuit identical
    to the reference, makes the comparison with published results direct,
    and avoids duplicating well-tested PennyLane code.

    Parameter count: 3 × n_qubits × n_layers (three Rot angles per qubit
    per layer, CNOTs are fixed).

    For config D (n=4, L=1): 12 trainable parameters.

    **Parameter layout:** shape ``(n_layers, n_qubits, 3)``, as required by
    ``qml.StronglyEntanglingLayers``. ``params[ℓ, i, :]`` = (φ, θ, ω) for
    qubit i in layer ℓ.

    See ``BaseAnsatz.init_params`` for the initialisation strategy.
    """

    def apply(self, params: ArrayLike, wires: Sequence[int]) -> None:
        """Apply SEL layers to the current circuit.

        Args:
            params: Shape ``(n_layers, len(wires), 3)``. Each slice
                ``params[ℓ, i, :]`` contains the three Rot angles
                (φ, θ, ω) for qubit i in layer ℓ.
            wires: Sequence of wire indices.

        Raises:
            ValueError: If ``params`` does not have shape
                ``(n_layers, len(wires), 3)``.
        """
        wires = list(wires)
        n_wires = len(wires)
        if params.ndim != 3 or params.shape[1] != n_wires or params.shape[2] != 3:
            raise ValueError(
                f"params must have shape (n_layers, {n_wires}, 3), got {params.shape}"
            )
        qml.StronglyEntanglingLayers(params, wires=wires)

    def n_params(self, n_qubits: int, n_layers: int) -> int:
        """Return 3 × n_qubits × n_layers (three Rot angles per qubit per layer).

        Args:
            n_qubits: Number of qubits.
            n_layers: Number of SEL layers.

        Returns:
            Total trainable parameter count.
        """
        return 3 * n_qubits * n_layers

    def init_params(self, n_qubits: int, n_layers: int, seed: int = 0) -> np.ndarray:
        """Return initial parameters drawn from N(0, 0.01).

        Args:
            n_qubits: Number of qubits.
            n_layers: Number of layers.
            seed: RNG seed.

        Returns:
            np.ndarray of shape ``(n_layers, n_qubits, 3)``, dtype float64.
        """
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, 0.01, size=(n_layers, n_qubits, 3))
