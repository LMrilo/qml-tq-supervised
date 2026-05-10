"""Tests for qml_classifier.encoding.iqp."""

from itertools import combinations

import numpy as np
import pennylane as qml
import pytest

from qml_classifier.encoding.base import BaseEncoding
from qml_classifier.encoding.iqp import IQPEncoding


# ---------------------------------------------------------------------------
# Contract and interface
# ---------------------------------------------------------------------------


def test_iqp_encoding_is_base_encoding():
    assert isinstance(IQPEncoding(), BaseEncoding)


def test_iqp_encoding_n_params_is_zero():
    encoding = IQPEncoding()
    assert encoding.n_params(4) == 0
    assert encoding.n_params(7) == 0


def test_iqp_encoding_validates_input_length():
    """len(inputs) != len(wires) must raise ValueError before any gate."""
    encoding = IQPEncoding()
    with pytest.raises(ValueError, match="len\\(inputs\\)"):
        encoding.apply(np.array([0.1, 0.2, 0.3]), wires=[0, 1, 2, 3])


# ---------------------------------------------------------------------------
# Tape structural tests
# ---------------------------------------------------------------------------


def test_iqp_encoding_tape_structure():
    """n qubits → exactly n H + n Rz + C(n,2) IsingZZ gates, in that order."""
    n_qubits = 4
    inputs = np.array([0.3, 0.7, 1.2, 2.1])
    encoding = IQPEncoding()

    with qml.tape.QuantumTape() as tape:
        encoding.apply(inputs, wires=range(n_qubits))

    n_pairs = n_qubits * (n_qubits - 1) // 2
    ops = tape.operations

    assert len(ops) == n_qubits + n_qubits + n_pairs
    assert all(isinstance(op, qml.Hadamard) for op in ops[:n_qubits])
    assert all(isinstance(op, qml.RZ) for op in ops[n_qubits : 2 * n_qubits])
    assert all(isinstance(op, qml.IsingZZ) for op in ops[2 * n_qubits :])


def test_iqp_encoding_starts_with_hadamard():
    """First n ops are Hadamard gates applied to wires 0..n-1 in order."""
    n_qubits = 3
    inputs = np.array([0.5, 1.0, 1.5])
    encoding = IQPEncoding()

    with qml.tape.QuantumTape() as tape:
        encoding.apply(inputs, wires=range(n_qubits))

    h_ops = tape.operations[:n_qubits]
    assert all(isinstance(op, qml.Hadamard) for op in h_ops)
    assert [op.wires[0] for op in h_ops] == list(range(n_qubits))


def test_iqp_encoding_rz_angles_match_inputs():
    """Rz gate angles equal the raw input values (no rescaling)."""
    n_qubits = 4
    inputs = np.array([0.2, 0.6, 1.1, 2.4])
    encoding = IQPEncoding()

    with qml.tape.QuantumTape() as tape:
        encoding.apply(inputs, wires=range(n_qubits))

    rz_ops = tape.operations[n_qubits : 2 * n_qubits]
    for op, x in zip(rz_ops, inputs):
        assert np.isclose(op.parameters[0], float(x))


def test_iqp_encoding_zz_angles_match_canonical():
    """IsingZZ angles use the canonical (π−x_i)(π−x_j) form from Havlíček 2019.

    Verifies both the angle values and that the simpler product form x_i*x_j
    is NOT being used. At inputs where (π−xi)(π−xj) ≠ xi*xj, the test would
    fail if the product form were accidentally used.
    """
    n_qubits = 4
    inputs = np.array([0.2, 0.6, 1.1, 2.4])
    encoding = IQPEncoding()

    with qml.tape.QuantumTape() as tape:
        encoding.apply(inputs, wires=range(n_qubits))

    n_pairs = n_qubits * (n_qubits - 1) // 2
    zz_ops = tape.operations[2 * n_qubits : 2 * n_qubits + n_pairs]

    expected_angles = [
        (np.pi - xi) * (np.pi - xj) for xi, xj in combinations(inputs, 2)
    ]
    for op, expected in zip(zz_ops, expected_angles):
        assert np.isclose(op.parameters[0], expected)

    # Explicit anti-regression: canonical form != product form for these inputs.
    product_angles = [xi * xj for xi, xj in combinations(inputs, 2)]
    assert not all(
        np.isclose(c, p) for c, p in zip(expected_angles, product_angles)
    ), "canonical and product forms are identical for this input — choose a different fixture"


# ---------------------------------------------------------------------------
# Correctness — uniform basis-state probabilities at zero inputs
# ---------------------------------------------------------------------------


def test_iqp_encoding_zero_inputs_equal_probabilities():
    """All-zero inputs → uniform basis-state probabilities |⟨k|ψ⟩|² = 1/2^n.

    At x_i = 0 for all i:
    - H layer: uniform superposition, all amplitudes = 1/√2^n.
    - Rz(0) = identity (no effect).
    - IsingZZ(π²) per pair: adds phases only (IsingZZ is diagonal in the
      computational basis). Phase gates preserve |amplitude|, so
      |⟨k|ψ⟩|² = 1/2^n remains exact for all 2^n basis states k.

    This test uses probabilities, not amplitudes. The state after IsingZZ(π²)
    is NOT in uniform complex superposition — only the magnitudes are uniform.
    """
    n_qubits = 4
    inputs = np.zeros(n_qubits)
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(x):
        IQPEncoding().apply(x, wires=range(n_qubits))
        return qml.state()

    state = circuit(inputs)
    probs = np.abs(state) ** 2
    expected = np.ones(2**n_qubits) / (2**n_qubits)
    np.testing.assert_allclose(probs, expected, atol=1e-7)
