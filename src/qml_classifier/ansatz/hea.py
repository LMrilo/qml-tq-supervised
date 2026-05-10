"""Hardware Efficient Ansatz: alternating Ry/Rz rotations with linear CNOT chain."""

from collections.abc import Sequence

import numpy as np
import pennylane as qml

from qml_classifier._typing import ArrayLike
from qml_classifier.ansatz.base import BaseAnsatz


class HardwareEfficientAnsatz(BaseAnsatz):
    """Hardware Efficient Ansatz (HEA) with linear entanglement.

    Each layer applies:
    1. A single-qubit rotation block: Ry(θ) then Rz(φ) on every qubit.
    2. A CNOT entangling chain: CNOT(0→1), CNOT(1→2), ..., CNOT(n-2→n-1).

    Circuit structure for n qubits, L layers::

        [Layer ℓ = 0 … L−1]
          Ry(θ_{ℓ,0})  Rz(φ_{ℓ,0})  Ry(θ_{ℓ,1})  Rz(φ_{ℓ,1})  ...  Ry(θ_{ℓ,n-1})  Rz(φ_{ℓ,n-1})
          CNOT(0,1)  CNOT(1,2)  ...  CNOT(n-2, n-1)

    Parameter count: 2 × n_qubits × n_layers (Ry and Rz per qubit per layer;
    CNOTs are fixed, unparameterised).

    For config A/B/D (n=4, L=1): 8 trainable parameters.
    For config C (n=7, L=1):    14 trainable parameters.

    **Gate choices:**
    - Ry: produces real amplitudes, aligns with angle-encoding convention.
    - Rz: adds phase structure orthogonal to Ry, increasing expressibility
      without doubling the qubit count.
    - CNOT linear chain: nearest-neighbour connectivity, native on most
      superconducting hardware. Sufficient entanglement for shallow circuits
      on this problem; avoids the overhead of all-to-all connectivity.

    **Parameter layout:** ``params[ℓ, i, 0]`` = Ry angle for qubit i in
    layer ℓ; ``params[ℓ, i, 1]`` = Rz angle. Shape: (n_layers, n_qubits, 2).

    See ``BaseAnsatz.init_params`` for the initialisation strategy.
    """

    def apply(self, params: ArrayLike, wires: Sequence[int]) -> None:
        """Apply HEA layers to the current circuit.

        Args:
            params: Shape ``(n_layers, len(wires), 2)``. ``params[ℓ, i, 0]``
                is the Ry angle and ``params[ℓ, i, 1]`` is the Rz angle for
                qubit i in layer ℓ.
            wires: Sequence of wire indices.

        Raises:
            ValueError: If ``params`` does not have shape
                ``(n_layers, len(wires), 2)``.
        """
        wires = list(wires)
        n_wires = len(wires)
        if params.ndim != 3 or params.shape[1] != n_wires or params.shape[2] != 2:
            raise ValueError(
                f"params must have shape (n_layers, {n_wires}, 2), got {params.shape}"
            )
        n_layers = params.shape[0]
        for layer in range(n_layers):
            for i, w in enumerate(wires):
                qml.RY(params[layer, i, 0], wires=w)
                qml.RZ(params[layer, i, 1], wires=w)
            for i in range(n_wires - 1):
                qml.CNOT(wires=[wires[i], wires[i + 1]])

    def n_params(self, n_qubits: int, n_layers: int) -> int:
        """Return 2 × n_qubits × n_layers (Ry + Rz per qubit per layer).

        Args:
            n_qubits: Number of qubits.
            n_layers: Number of HEA layers.

        Returns:
            Total trainable parameter count.
        """
        return 2 * n_qubits * n_layers

    def init_params(self, n_qubits: int, n_layers: int, seed: int = 0) -> np.ndarray:
        """Return initial parameters drawn from N(0, 0.01).

        Args:
            n_qubits: Number of qubits.
            n_layers: Number of layers.
            seed: RNG seed.

        Returns:
            np.ndarray of shape ``(n_layers, n_qubits, 2)``, dtype float64.
        """
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, 0.01, size=(n_layers, n_qubits, 2))
