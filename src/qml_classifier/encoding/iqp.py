"""IQP encoding: Hadamard initialisation + diagonal Rz + pairwise IsingZZ interactions."""

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pennylane as qml

from qml_classifier._typing import ArrayLike
from qml_classifier.encoding.base import BaseEncoding


class IQPEncoding(BaseEncoding):
    """Instantaneous Quantum Polynomial (IQP) feature map.

    Implements the two-qubit feature map from Havlíček et al. 2019,
    "Supervised learning with quantum-enhanced feature spaces,"
    Nature 567, 209–212.

    Circuit structure for n qubits (1 layer, hardcoded)::

        H(0)  H(1)  ...  H(n-1)                            [uniform superposition]
        Rz(x_0)  Rz(x_1)  ...  Rz(x_{n-1})                [diagonal encoding]
        IsingZZ((π−x_i)(π−x_j))  for all i < j             [pairwise interactions]

    Total gates for n qubits: n + n + C(n, 2).
    For n=4 (config B): 14 gates (4 H + 4 Rz + 6 IsingZZ).

    **Canonical interaction angle:**
    The pairwise IsingZZ angle follows Havlíček et al.'s feature map:
    ``(π − x_i)(π − x_j)``. Some textbook presentations use the simpler
    product ``x_i * x_j`` — that form is *not* used here. The difference
    is not cosmetic:

    - At ``x_i = x_j = 0`` (feature minimum after MinMax scaling): angle = π²,
      near-maximal ZZ interaction.
    - At ``x_i = x_j = π`` (feature maximum): angle = 0, no interaction.

    With inputs in [0, π] from MinMaxScaler, small feature values produce
    strong pairwise entanglement; large values produce none. The product form
    inverts this semantics. Using the canonical form makes the comparison to
    Havlíček et al. direct and the deviation from the simpler form explicit.

    Note on PennyLane convention: ``qml.IsingZZ(φ)`` implements
    ``exp(−iφ/2 · Z⊗Z)``. The Havlíček gate is ``exp(iφ Z⊗Z)``, so a
    sign and factor-of-2 differ. The canonical interaction *angle*
    ``(π − x_i)(π − x_j)`` is preserved; only the unitary convention
    differs. This is consistent with standard PennyLane usage of IsingZZ
    as a two-qubit entangling gate for IQP-style circuits.

    **Why Hadamard is mandatory:**
    Without the H layer, Rz|0⟩ = e^{−iθ/2}|0⟩ is a global phase and
    IsingZZ on a computational-basis state adds only local phases — both
    unobservable. The H layer is the sole source of superposition and is
    non-negotiable for the encoding to carry information.

    **n_layers hardcoded to 1:**
    IQP encoding is used only in config B at L=1. A depth parameter would
    be a meaningless argument always ignored, so it is omitted.

    This encoding introduces no trainable parameters: n_params() == 0.
    """

    def apply(self, inputs: ArrayLike, wires: Sequence[int]) -> None:
        """Apply the IQP feature map to the current circuit.

        Args:
            inputs: 1-D array of preprocessed feature values, shape
                ``(len(wires),)``. Expected range [0, π] after MinMaxScaler.
            wires: Sequence of wire indices, one per feature.

        Raises:
            ValueError: If ``len(inputs) != len(wires)``.
        """
        if len(inputs) != len(wires):
            raise ValueError(
                f"len(inputs)={len(inputs)} must equal len(wires)={len(wires)}"
            )
        for w in wires:
            qml.Hadamard(wires=w)
        for x, w in zip(inputs, wires):
            qml.RZ(float(x), wires=w)
        for (xi, wi), (xj, wj) in combinations(zip(inputs, wires), 2):
            qml.IsingZZ(float((np.pi - xi) * (np.pi - xj)), wires=[wi, wj])

    def n_params(self, n_qubits: int) -> int:
        """Return 0: IQPEncoding has no trainable parameters.

        Args:
            n_qubits: Number of qubits (unused; present for interface conformance).

        Returns:
            0 — gate angles are functions of input features, not optimisation
            variables.
        """
        return 0
