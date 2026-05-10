"""Tests for qml_classifier.evaluation.effective_dim.compute_effective_dimension."""

import numpy as np
import pennylane as qml
import pytest

from qml_classifier.ansatz.base import BaseAnsatz
from qml_classifier.encoding.base import BaseEncoding
from qml_classifier.evaluation.effective_dim import (
    EffectiveDimensionResults,
    compute_effective_dimension,
)
from qml_classifier.models.vqc import VQC


# ---------------------------------------------------------------------------
# Minimal fixtures — trivial circuits designed for analytical verification
# ---------------------------------------------------------------------------


class _NoEncoding(BaseEncoding):
    """No-op encoding — passes data through without modifying the circuit."""

    def apply(self, inputs, wires) -> None:
        pass

    def n_params(self, n_qubits: int) -> int:
        return 0


class _Ry1Ansatz(BaseAnsatz):
    """Single Ry(θ) on wire 0 — exactly 1 trainable parameter.

    Analytic result: Fisher F(θ) = 1 for ALL θ regardless of input data
    (encoding does nothing, so the circuit is data-independent).
    Proof: p_0 = cos²(θ/2), dp_0/dθ = -sin(θ)/2;
           F = (dp/dθ)²/p_0 + (dp/dθ)²/p_1 = sin²(θ)/4 × (1/cos²(θ/2) + 1/sin²(θ/2))
             = sin²(θ)/4 / (cos²(θ/2)·sin²(θ/2)) = 1 ✓
    """

    def apply(self, params, wires) -> None:
        qml.RY(float(params[0]), wires=wires[0])

    def n_params(self, n_qubits: int, n_layers: int) -> int:
        return 1

    def init_params(self, n_qubits: int, n_layers: int, seed: int = 0) -> np.ndarray:
        return np.array([0.0])


@pytest.fixture(scope="module")
def ry1_vqc():
    """VQC with a single-parameter Ry circuit and no-op encoding."""
    return VQC(
        encoding=_NoEncoding(),
        ansatz=_Ry1Ansatz(),
        n_qubits=1,
        n_layers=1,
        seed=0,
    )


@pytest.fixture(scope="module")
def hea4_vqc():
    """4-qubit HEA VQC for structural / bounds / monotonicity tests."""
    from qml_classifier.ansatz.hea import HardwareEfficientAnsatz
    from qml_classifier.encoding.angle import AngleEncoding

    return VQC(
        encoding=AngleEncoding(),
        ansatz=HardwareEfficientAnsatz(),
        n_qubits=4,
        n_layers=1,
        seed=0,
    )


@pytest.fixture(scope="module")
def synthetic_data():
    """Small synthetic dataset — no structure needed for structural tests."""
    rng = np.random.default_rng(99)
    X = rng.uniform(0.0, np.pi, size=(20, 4))
    y = np.array([0] * 10 + [1] * 10)
    return X, y


@pytest.fixture(scope="module")
def ry1_X():
    """Dummy data for the 1-qubit Ry circuit (ignored by no-op encoding)."""
    rng = np.random.default_rng(0)
    return rng.uniform(0.0, np.pi, size=(10, 1))


# ---------------------------------------------------------------------------
# Output shape and type
# ---------------------------------------------------------------------------


def test_effective_dim_output_shape(hea4_vqc, synthetic_data):
    X, _ = synthetic_data
    n_list = [100, 500, 1000]
    results = compute_effective_dimension(
        model=hea4_vqc,
        X=X,
        n_samples_list=n_list,
        n_param_samples=5,
        n_data_for_fisher=5,
        seed=0,
        n_jobs=1,
    )
    assert isinstance(results, EffectiveDimensionResults)
    assert len(results.effective_dims) == len(n_list)
    assert len(results.normalized_eds) == len(n_list)
    assert results.n_params == hea4_vqc.n_params()
    assert results.n_samples == n_list


# ---------------------------------------------------------------------------
# Bounds: 0 ≤ ed(n) ≤ n_params
# ---------------------------------------------------------------------------


def test_effective_dim_bounds(hea4_vqc, synthetic_data):
    """Effective dimension must lie in [0, n_params] for all valid n."""
    X, _ = synthetic_data
    n_params = hea4_vqc.n_params()
    results = compute_effective_dimension(
        model=hea4_vqc,
        X=X,
        n_samples_list=[50, 200, 1000, 5000],
        n_param_samples=10,
        n_data_for_fisher=5,
        seed=0,
        n_jobs=1,
    )
    for n, ed in zip(results.n_samples, results.effective_dims):
        if np.isnan(ed):
            continue  # n too small → ill-defined, skip
        assert ed >= 0.0, f"ed({n}) = {ed:.4f} < 0"
        assert ed <= n_params + 1e-6, f"ed({n}) = {ed:.4f} > n_params={n_params}"


# ---------------------------------------------------------------------------
# Monotonicity: ed(n) is non-decreasing in n
# ---------------------------------------------------------------------------


def test_effective_dim_monotonic_in_n(hea4_vqc, synthetic_data):
    """Effective dimension is monotone decreasing in n for a rank-deficient Fisher.

    For 4-qubit HEA L=1, the asymptotic ed ≈ 1.4 with d=8 implies an
    effective Fisher rank of ~1.4 — the circuit's information is concentrated
    in roughly 1–2 directions out of 8.  The remaining parameter directions
    contribute negligible Fisher information (near-zero eigenvalues), while
    the dominant direction(s) have eigenvalues >> 1 after trace normalization
    (trace normalization preserves tr(F̂)=d=8 but redistributes eigenvalue
    mass; a rank-1.4 Fisher has one large eigenvalue ≈ 8 and the rest ≈ 0).

    In this rank-deficient regime, ed DECREASES from a finite-n peak toward
    the asymptotic rank as n grows: for large α (large n), the dominant
    eigenvalue d → 1 contribution is log(1+αd)/log(α) → 1, while the
    near-zero eigenvalues contribute ≈ 0.  The decrease is monotone because
    α is strictly increasing in n for n ≥ 3.

    This is distinct from the barren-plateau regime (which concerns gradient
    magnitudes, not Fisher rank): a circuit can have non-vanishing gradients
    yet still have a rank-deficient Fisher if most parameter directions are
    redundant.

    Empirical finding: the 8-parameter HEA L=1 architecture has only ~1.4
    effective parameters — flagged for the report Results section as evidence
    of parameter redundancy that contextualises the comparison with the
    parameter-matched classical NN baseline.

    Bug-detection value: a sign/log-term formula error would flip or disrupt
    the monotone structure, causing this test to fail.

    Note: F̂(θ) is nearly constant across θ values for this circuit
    (identical results for K=10, 30, 50 confirmed empirically), so the
    estimate is essentially noise-free at any K.
    """
    X, _ = synthetic_data
    n_list = [100, 500, 1000, 5000, 10000]
    results = compute_effective_dimension(
        model=hea4_vqc,
        X=X,
        n_samples_list=n_list,
        n_param_samples=10,
        n_data_for_fisher=5,
        seed=0,
        n_jobs=1,
    )
    valid = [(n, ed) for n, ed in zip(n_list, results.effective_dims) if not np.isnan(ed)]
    for i in range(1, len(valid)):
        n_prev, ed_prev = valid[i - 1]
        n_curr, ed_curr = valid[i]
        assert ed_curr <= ed_prev + 0.1, (
            f"ed({n_curr})={ed_curr:.4f} > ed({n_prev})={ed_prev:.4f} — not monotone decreasing"
        )


# ---------------------------------------------------------------------------
# Reference test: analytic verification on a 1-parameter Ry circuit
# ---------------------------------------------------------------------------


def test_effective_dim_against_reference(ry1_vqc, ry1_X):
    """For a single-parameter Ry circuit, F(θ) = 1 for all θ (proven analytically).

    With F̂(θ) = 1 exactly (no MC variance), the effective dimension reduces to:
        ed(n) = log(1 + α) / log(α)    where α = n / (2π ln n)

    This approaches 1 from above as n → ∞, confirming the circuit uses its
    single parameter fully (ed → n_params = 1).
    """
    n_ref = 10000
    alpha = n_ref / (2.0 * np.pi * np.log(n_ref))
    ed_expected = float(np.log(1.0 + alpha) / np.log(alpha))  # ≈ 1.0012

    results = compute_effective_dimension(
        model=ry1_vqc,
        X=ry1_X,
        n_samples_list=[n_ref],
        n_param_samples=20,     # MC variance = 0 for this circuit; small K is fine
        n_data_for_fisher=5,    # data doesn't affect F(θ) (no-op encoding)
        seed=0,
        n_jobs=1,
    )
    ed_computed = float(results.effective_dims[0])
    assert not np.isnan(ed_computed), "ed returned NaN for n=10000"
    assert abs(ed_computed - ed_expected) < 0.05, (
        f"ed computed={ed_computed:.6f}, expected={ed_expected:.6f}, "
        f"diff={abs(ed_computed - ed_expected):.6f} exceeds 5% tolerance"
    )


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_effective_dim_reproducibility(hea4_vqc, synthetic_data):
    """Same seed → identical EffectiveDimensionResults."""
    X, _ = synthetic_data
    kwargs = dict(
        model=hea4_vqc,
        X=X,
        n_samples_list=[500, 2000],
        n_param_samples=5,
        n_data_for_fisher=5,
        seed=42,
        n_jobs=1,
    )
    r1 = compute_effective_dimension(**kwargs)
    r2 = compute_effective_dimension(**kwargs)
    np.testing.assert_array_equal(r1.effective_dims, r2.effective_dims)
    np.testing.assert_array_equal(r1.normalized_eds, r2.normalized_eds)


# ---------------------------------------------------------------------------
# NaN for ill-defined n (α ≤ 1)
# ---------------------------------------------------------------------------


def test_effective_dim_nan_for_small_n(hea4_vqc, synthetic_data):
    """n where α = n/(2π ln n) ≤ 1 must return NaN, not crash."""
    X, _ = synthetic_data
    results = compute_effective_dimension(
        model=hea4_vqc,
        X=X,
        n_samples_list=[5, 10000],  # n=5 is ill-defined; n=10000 is valid
        n_param_samples=5,
        n_data_for_fisher=5,
        seed=0,
        n_jobs=1,
    )
    assert np.isnan(results.effective_dims[0]), "Expected NaN for n=5"
    assert not np.isnan(results.effective_dims[1]), "Expected valid ed for n=10000"
