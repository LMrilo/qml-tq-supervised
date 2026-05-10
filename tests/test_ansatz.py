"""Tests for qml_classifier.ansatz: BaseAnsatz, HardwareEfficientAnsatz, StronglyEntanglingAnsatz."""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import pytest

from qml_classifier.ansatz.base import BaseAnsatz
from qml_classifier.ansatz.hea import HardwareEfficientAnsatz
from qml_classifier.ansatz.sel import StronglyEntanglingAnsatz


# ---------------------------------------------------------------------------
# BaseAnsatz — contract enforcement
# ---------------------------------------------------------------------------


def test_base_ansatz_not_instantiable():
    """BaseAnsatz is abstract and must not be instantiable directly."""
    with pytest.raises(TypeError):
        BaseAnsatz()  # type: ignore[abstract]


def test_incomplete_subclass_not_instantiable():
    """A subclass missing any abstract method raises TypeError.

    Cements the contract against future base-class refactors that might
    accidentally provide default implementations.
    """

    class MissingApply(BaseAnsatz):
        def n_params(self, n, l):
            return 0

        def init_params(self, n, l, seed=0):
            return np.zeros((l, n, 2))

    class MissingNParams(BaseAnsatz):
        def apply(self, params, wires):
            pass

        def init_params(self, n, l, seed=0):
            return np.zeros((l, n, 2))

    class MissingInitParams(BaseAnsatz):
        def apply(self, params, wires):
            pass

        def n_params(self, n, l):
            return 0

    with pytest.raises(TypeError):
        MissingApply()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        MissingNParams()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        MissingInitParams()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# HEA — interface and n_params
# ---------------------------------------------------------------------------


def test_hea_is_base_ansatz():
    assert isinstance(HardwareEfficientAnsatz(), BaseAnsatz)


def test_hea_n_params():
    """2 × n_qubits × n_layers across representative configurations."""
    hea = HardwareEfficientAnsatz()
    assert hea.n_params(4, 1) == 8    # config A/B/D primary
    assert hea.n_params(4, 2) == 16   # L=2 doubles params
    assert hea.n_params(7, 1) == 14   # config C


# ---------------------------------------------------------------------------
# SEL — interface and n_params
# ---------------------------------------------------------------------------


def test_sel_is_base_ansatz():
    assert isinstance(StronglyEntanglingAnsatz(), BaseAnsatz)


def test_sel_n_params():
    """3 × n_qubits × n_layers across representative configurations."""
    sel = StronglyEntanglingAnsatz()
    assert sel.n_params(4, 1) == 12   # config D
    assert sel.n_params(4, 2) == 24
    assert sel.n_params(7, 1) == 21


# ---------------------------------------------------------------------------
# HEA — parameter initialisation
# ---------------------------------------------------------------------------


def test_hea_init_params_shape():
    hea = HardwareEfficientAnsatz()
    p = hea.init_params(4, 1)
    assert p.shape == (1, 4, 2)
    p2 = hea.init_params(7, 2)
    assert p2.shape == (2, 7, 2)


def test_hea_init_params_reproducible():
    """Same seed → identical parameter arrays."""
    hea = HardwareEfficientAnsatz()
    p1 = hea.init_params(4, 1, seed=42)
    p2 = hea.init_params(4, 1, seed=42)
    np.testing.assert_array_equal(p1, p2)


def test_hea_init_params_different_seeds_differ():
    hea = HardwareEfficientAnsatz()
    p1 = hea.init_params(4, 1, seed=0)
    p2 = hea.init_params(4, 1, seed=1)
    assert not np.allclose(p1, p2)


# ---------------------------------------------------------------------------
# SEL — parameter initialisation
# ---------------------------------------------------------------------------


def test_sel_init_params_shape():
    sel = StronglyEntanglingAnsatz()
    p = sel.init_params(4, 1)
    assert p.shape == (1, 4, 3)
    p2 = sel.init_params(7, 2)
    assert p2.shape == (2, 7, 3)


# ---------------------------------------------------------------------------
# HEA — tape structure (params are actually in the circuit)
# ---------------------------------------------------------------------------


def test_hea_tape_structure():
    """n_qubits Ry + n_qubits Rz + (n_qubits−1) CNOT per layer."""
    n_qubits, n_layers = 4, 1
    hea = HardwareEfficientAnsatz()
    params = hea.init_params(n_qubits, n_layers, seed=0)

    with qml.tape.QuantumTape() as tape:
        hea.apply(params, wires=range(n_qubits))

    ops = tape.operations
    expected_per_layer = 2 * n_qubits + (n_qubits - 1)   # Ry+Rz+CNOT chain
    assert len(ops) == n_layers * expected_per_layer

    rotation_ops = [op for op in ops if isinstance(op, (qml.RY, qml.RZ))]
    cnot_ops = [op for op in ops if isinstance(op, qml.CNOT)]
    assert len(rotation_ops) == n_layers * 2 * n_qubits
    assert len(cnot_ops) == n_layers * (n_qubits - 1)


def test_hea_params_in_circuit():
    """Gate angles equal the supplied param values (no hardcoding)."""
    n_qubits, n_layers = 4, 1
    hea = HardwareEfficientAnsatz()
    params = hea.init_params(n_qubits, n_layers, seed=7)

    with qml.tape.QuantumTape() as tape:
        hea.apply(params, wires=range(n_qubits))

    ry_ops = [op for op in tape.operations if isinstance(op, qml.RY)]
    rz_ops = [op for op in tape.operations if isinstance(op, qml.RZ)]

    for i, (ry_op, rz_op) in enumerate(zip(ry_ops, rz_ops)):
        assert np.isclose(float(ry_op.parameters[0]), float(params[0, i, 0]))
        assert np.isclose(float(rz_op.parameters[0]), float(params[0, i, 1]))


def test_hea_validates_params_shape():
    """Wrong params shape raises ValueError before any gate is applied."""
    hea = HardwareEfficientAnsatz()
    bad_params = np.zeros((1, 3, 2))   # 3 qubits, but we pass 4 wires
    with pytest.raises(ValueError, match="params must have shape"):
        hea.apply(bad_params, wires=range(4))


def test_sel_validates_params_shape():
    sel = StronglyEntanglingAnsatz()
    bad_params = np.zeros((1, 3, 3))   # 3 qubits, but we pass 4 wires
    with pytest.raises(ValueError, match="params must have shape"):
        sel.apply(bad_params, wires=range(4))


# ---------------------------------------------------------------------------
# Unitarity — circuit output is a normalised quantum state
# ---------------------------------------------------------------------------


def test_hea_unitarity():
    """HEA output state has norm 1 (no NaN/Inf, valid quantum state)."""
    n_qubits, n_layers = 4, 1
    hea = HardwareEfficientAnsatz()
    params = hea.init_params(n_qubits, n_layers, seed=0)
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(p):
        hea.apply(p, wires=range(n_qubits))
        return qml.state()

    state = circuit(params)
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_sel_unitarity():
    """SEL output state has norm 1."""
    n_qubits, n_layers = 4, 1
    sel = StronglyEntanglingAnsatz()
    params = sel.init_params(n_qubits, n_layers, seed=0)
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(p):
        sel.apply(p, wires=range(n_qubits))
        return qml.state()

    state = circuit(params)
    assert np.isclose(np.linalg.norm(state), 1.0)


# ---------------------------------------------------------------------------
# Gradient non-zero — barren-plateau diagnostic at initialisation
# ---------------------------------------------------------------------------


def test_hea_gradient_nonzero():
    """Gradient of ⟨Z₀⟩ w.r.t. HEA params is non-zero at N(0, 0.01) init.

    A near-zero gradient at init (before any training) would indicate the
    circuit is in the barren-plateau regime. With N(0, 0.01) parameters
    and a shallow 4-qubit circuit, gradients are expected to be O(σ) ≈ 0.01.
    """
    n_qubits, n_layers = 4, 1
    hea = HardwareEfficientAnsatz()
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(params):
        hea.apply(params, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    params = pnp.array(hea.init_params(n_qubits, n_layers, seed=0), requires_grad=True)
    grad = qml.grad(circuit)(params)
    assert np.linalg.norm(grad) > 1e-10


def test_sel_gradient_nonzero():
    """Gradient of ⟨Z₀⟩ w.r.t. SEL params is non-zero at N(0, 0.01) init."""
    n_qubits, n_layers = 4, 1
    sel = StronglyEntanglingAnsatz()
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(params):
        sel.apply(params, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    params = pnp.array(sel.init_params(n_qubits, n_layers, seed=0), requires_grad=True)
    grad = qml.grad(circuit)(params)
    assert np.linalg.norm(grad) > 1e-10
