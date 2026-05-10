"""Angle encoding: maps each input feature to an Ry rotation on one qubit."""

from collections.abc import Sequence

import pennylane as qml

from qml_classifier._typing import ArrayLike
from qml_classifier.encoding.base import BaseEncoding


class AngleEncoding(BaseEncoding):
    """Maps each input feature to an Ry rotation on the corresponding qubit.

    Circuit structure for n qubits::

        Ry(x_0) on wire 0
        Ry(x_1) on wire 1
        ...
        Ry(x_{n-1}) on wire n-1

    Input range: designed for [0, π], which the preprocessing pipeline
    (MinMaxScaler) guarantees for training data. At θ=0 the qubit is in |0⟩
    (⟨Z⟩=+1); at θ=π it is in |1⟩ (⟨Z⟩=-1). Test-set values may fall
    slightly outside [0, π] — this is expected and does not cause errors.

    Gate choice — Ry over Rx and Rz:
        - Rz|0⟩ = e^{−iθ/2}|0⟩: a global phase on the computational-basis
          state |0⟩ with no observable effect, making Rz useless as a
          standalone encoding gate.
        - Rx and Ry are informationally equivalent for encoding, but Ry
          produces real amplitudes — cos(θ/2)|0⟩ + sin(θ/2)|1⟩ — which
          are easier to reason about analytically and align with QML
          literature convention (Schuld et al., Havlíček et al.).

    This encoding introduces no trainable parameters: n_params() == 0.
    The Ry angles are the preprocessed input features themselves, not
    optimisation variables. Only the downstream ansatz contributes trainable
    parameters to the VQC.
    """

    def apply(self, inputs: ArrayLike, wires: Sequence[int]) -> None:
        """Apply Ry(x_i) to wire i for each feature x_i.

        Args:
            inputs: 1-D array of feature values, shape ``(len(wires),)``.
                Expected range [0, π] after preprocessing.
            wires: Sequence of wire indices, one per feature.

        Raises:
            ValueError: If ``len(inputs) != len(wires)``.
        """
        if len(inputs) != len(wires):
            raise ValueError(
                f"len(inputs)={len(inputs)} must equal len(wires)={len(wires)}"
            )
        for x, w in zip(inputs, wires):
            # float() cast: inputs are non-differentiable data, not optimisation
            # variables, so no gradient tracking is needed. The cast normalises
            # numpy scalar subtypes (e.g. np.float32) that can silently misbehave
            # in some PennyLane backends.
            qml.RY(float(x), wires=w)

    def n_params(self, n_qubits: int) -> int:
        """Return 0: AngleEncoding has no trainable parameters.

        Args:
            n_qubits: Number of qubits (unused; present for interface conformance).

        Returns:
            0 — gate angles are input features, not optimisation variables.
        """
        return 0
