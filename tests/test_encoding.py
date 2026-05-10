"""Tests for qml_classifier.encoding.base and qml_classifier.encoding.angle."""

import numpy as np
import pennylane as qml
import pytest

from qml_classifier.encoding.angle import AngleEncoding
from qml_classifier.encoding.base import BaseEncoding


# ---------------------------------------------------------------------------
# BaseEncoding — contract enforcement
# ---------------------------------------------------------------------------


def test_base_encoding_not_instantiable():
    """BaseEncoding is abstract and must not be instantiable directly."""
    with pytest.raises(TypeError):
        BaseEncoding()  # type: ignore[abstract]


def test_angle_encoding_is_base_encoding():
    assert isinstance(AngleEncoding(), BaseEncoding)


def test_incomplete_subclass_not_instantiable():
    """ABC enforcement: a subclass missing either abstract method raises TypeError.

    Cements the BaseEncoding contract against future base-class refactors that
    might accidentally weaken the ABC (e.g. providing a default implementation
    of one method).
    """
    class MissingApply(BaseEncoding):
        def n_params(self, n_qubits: int) -> int:
            return 0

    class MissingNParams(BaseEncoding):
        def apply(self, inputs: np.ndarray, wires) -> None:
            pass

    with pytest.raises(TypeError):
        MissingApply()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        MissingNParams()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# n_params — the mandatory test from CLAUDE.md
# ---------------------------------------------------------------------------


def test_angle_encoding_n_params_is_zero():
    encoding = AngleEncoding()
    assert encoding.n_params(4) == 0
    assert encoding.n_params(7) == 0


def test_encoding_n_params_matches_tape():
    """Structural verification: AngleEncoding adds exactly n_qubits Ry gates
    and no separate optimisation variables.

    Records the encoding onto a QuantumTape and checks that:
    - Exactly n_qubits operations are present (one Ry per qubit).
    - Every operation is an RY gate (no additional gate types).
    - n_params() == 0 is consistent with the circuit structure.
    """
    n_qubits = 4
    inputs = np.array([0.1, 0.5, 1.0, 2.0])
    encoding = AngleEncoding()

    with qml.tape.QuantumTape() as tape:
        encoding.apply(inputs, wires=range(n_qubits))

    assert encoding.n_params(n_qubits) == 0
    assert len(tape.operations) == n_qubits
    assert all(isinstance(op, qml.RY) for op in tape.operations)


# ---------------------------------------------------------------------------
# Encoding correctness — ⟨Z⟩ boundary diagnostic
# ---------------------------------------------------------------------------


def test_angle_encoding_z_expectation_at_zero():
    """Ry(0)|0⟩ = |0⟩  →  ⟨Z⟩ = +1."""
    dev = qml.device("default.qubit", wires=1)

    @qml.qnode(dev)
    def circuit(theta):
        AngleEncoding().apply(np.array([theta]), wires=[0])
        return qml.expval(qml.PauliZ(0))

    assert np.isclose(circuit(0.0), 1.0)


def test_angle_encoding_z_expectation_at_pi():
    """Ry(π)|0⟩ = |1⟩  →  ⟨Z⟩ = -1."""
    dev = qml.device("default.qubit", wires=1)

    @qml.qnode(dev)
    def circuit(theta):
        AngleEncoding().apply(np.array([theta]), wires=[0])
        return qml.expval(qml.PauliZ(0))

    assert np.isclose(circuit(np.pi), -1.0)


def test_angle_encoding_z_expectation_at_pi_over_2():
    """Ry(π/2)|0⟩ = (|0⟩+|1⟩)/√2  →  ⟨Z⟩ = 0."""
    dev = qml.device("default.qubit", wires=1)

    @qml.qnode(dev)
    def circuit(theta):
        AngleEncoding().apply(np.array([theta]), wires=[0])
        return qml.expval(qml.PauliZ(0))

    assert np.isclose(circuit(np.pi / 2), 0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# State correctness — analytic comparison
# ---------------------------------------------------------------------------


def test_angle_encoding_state_correctness():
    """Known inputs produce the analytically expected product state.

    For angle encoding: |ψ⟩ = ⊗_i (cos(θ_i/2)|0⟩ + sin(θ_i/2)|1⟩).
    Verified by comparing circuit output state with np.kron of single-qubit
    states.
    """
    n_qubits = 2
    thetas = np.array([np.pi / 3, np.pi / 4])
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(x):
        AngleEncoding().apply(x, wires=range(n_qubits))
        return qml.state()

    state = circuit(thetas)

    q0 = np.array([np.cos(thetas[0] / 2), np.sin(thetas[0] / 2)])
    q1 = np.array([np.cos(thetas[1] / 2), np.sin(thetas[1] / 2)])
    expected = np.kron(q0, q1)

    # Ry from |0⟩ produces real non-negative amplitudes; no abs() needed.
    # Using direct comparison: a phase-introducing bug would produce complex
    # or negative values that np.abs() would incorrectly accept.
    np.testing.assert_allclose(state, expected, atol=1e-7)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_angle_encoding_validates_input_length():
    """len(inputs) != len(wires) must raise ValueError.

    Validation fires before any qml.RY call, so no QNode context is needed.
    """
    encoding = AngleEncoding()
    with pytest.raises(ValueError, match="len\\(inputs\\)"):
        encoding.apply(np.array([0.1, 0.2, 0.3]), wires=[0, 1, 2, 3])
