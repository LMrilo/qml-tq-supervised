"""Effective dimension of a VQC per Abbas et al. (2021).

Reference: Abbas et al., "The power of quantum neural networks",
Nature Communications 12, 2021. https://doi.org/10.1038/s41467-021-22539-9

The effective dimension measures a quantum model's capacity via the
normalized Fisher information spectrum (eq. 5 of the paper). It answers:
"How many effective degrees of freedom does this model have as training
data grows?" A value near n_params indicates the model saturates its
parameter space; a small value indicates redundancy or over-parameterization.
"""

import os
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pennylane as qml
from joblib import Parallel, delayed
from scipy.special import logsumexp

if TYPE_CHECKING:
    from qml_classifier.models.vqc import VQC


@dataclass
class EffectiveDimensionResults:
    """Results from an effective-dimension computation.

    Attributes:
        n_samples: The ``n`` values passed in ``n_samples_list``.
        effective_dims: Effective dimension for each ``n``, shape ``(len(n_samples),)``.
        normalized_eds: ``effective_dims / n_params`` — fraction of parameters
            that are "effectively used". Shape ``(len(n_samples),)``.
        n_params: Total trainable parameter count of the model.
    """

    n_samples: list[int]
    effective_dims: np.ndarray
    normalized_eds: np.ndarray
    n_params: int


# ---------------------------------------------------------------------------
# Fisher matrix computation
# ---------------------------------------------------------------------------


def _fisher_one_theta(
    theta: np.ndarray,
    param_shape: tuple,
    X_subset: np.ndarray,
    encoding,
    ansatz,
    n_qubits: int,
) -> np.ndarray:
    """Classical Fisher information matrix F(θ) averaged over ``X_subset``.

    Builds a fresh probs QNode per call (workers cannot share QNodes across
    processes). Differentiates via manual parameter-shift, which is exact
    for Pauli-generator gates and compatible with ``interface='numpy'``
    (no autograd overhead, no tracer conflicts).

    Formula (eq. 15 in arxiv:2103.15191, the Abbas et al. companion paper):
        F_ij(θ, x) = sum_k  (1 / p_k)  *  (∂p_k/∂θ_i)  *  (∂p_k/∂θ_j)
        F(θ) = E_x[F(θ, x)]  ≈  mean over X_subset

    Measurement is on wire ``n_qubits - 1`` (the terminal target of HEA's
    forward CNOT chain), consistent with ``VQC._make_qnode``. Measuring
    wire 0 would make the Fisher matrix invariant to all qubits except 0
    (Z_0 commutes through every CNOT where qubit 0 is the control).

    The Bernoulli constraint ∂p_0/∂θ_i + ∂p_1/∂θ_i = 0 is verified
    diagnostically per data point (should hold to machine precision for
    exact parameter-shift on Pauli-generator gates).

    Args:
        theta: Flat parameter vector, shape ``(n_params,)``.
        param_shape: Shape to which ``theta`` is reshaped before passing to
            ``ansatz.apply`` (e.g. ``(n_layers, n_qubits, 2)`` for HEA).
        X_subset: Data subsample, shape ``(n_data_for_fisher, n_features)``.
        encoding: A stateless ``BaseEncoding`` instance.
        ansatz: A stateless ``BaseAnsatz`` instance.
        n_qubits: Number of qubits.

    Returns:
        Fisher matrix of shape ``(n_params, n_params)``.
    """
    n_params = len(theta)
    dev = qml.device("lightning.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="numpy")
    def probs_qnode(weights, inputs):
        encoding.apply(inputs, wires=range(n_qubits))
        ansatz.apply(weights, wires=range(n_qubits))
        return qml.probs(wires=[n_qubits - 1])

    F = np.zeros((n_params, n_params))

    for x in X_subset:
        p_raw = probs_qnode(theta.reshape(param_shape), x)  # shape (2,)
        # Clamp to [1e-7, 1-1e-7] — consistent with VQC's BCELoss clamping;
        # prevents division by near-zero without silently discarding signal.
        p = np.clip(p_raw, 1e-7, 1.0 - 1e-7)

        # Parameter-shift Jacobian: ∂p/∂θ_i = (p(θ+π/2·eᵢ) − p(θ−π/2·eᵢ)) / 2
        # Shape: (2, n_params)  — rows = outcomes {0,1}, cols = parameters
        jac = np.empty((2, n_params))
        for i in range(n_params):
            t_plus = theta.copy()
            t_minus = theta.copy()
            t_plus[i] += np.pi / 2
            t_minus[i] -= np.pi / 2
            jac[:, i] = (
                probs_qnode(t_plus.reshape(param_shape), x)
                - probs_qnode(t_minus.reshape(param_shape), x)
            ) / 2.0

        # Diagnostic: Bernoulli constraint ∂p_0 + ∂p_1 = 0 (since p_0 + p_1 = 1).
        # Violated only by numerical noise; threshold 1e-6 is ~1e10× machine eps.
        violation = np.max(np.abs(jac[0] + jac[1]))
        if violation > 1e-6:
            warnings.warn(
                f"Bernoulli constraint violated ({violation:.2e}); "
                "Fisher matrix may be slightly biased.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Accumulate: F += sum_k (1/p_k) * outer(jac[k], jac[k])
        for k in range(2):
            g = jac[k]
            F += np.outer(g, g) / p[k]

    return F / len(X_subset)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def compute_effective_dimension(
    model: "VQC",
    X: np.ndarray,
    n_samples_list: list[int],
    n_param_samples: int = 100,
    n_data_for_fisher: int = 100,
    seed: int = 0,
    n_jobs: int = -1,
) -> EffectiveDimensionResults:
    """Compute the effective dimension of a VQC per Abbas et al. (2021), eq. 5.

    Effective dimension formula (eq. 5, Abbas et al.):

        d_eff(n) = 2 log(mean_θ sqrt(det(I_d + α · F̂(θ)))) / log(α)

    where:
        α = n / (2π log n)
        F̂(θ) = F(θ) · d / tr(F(θ))   [trace-normalised; factor d is critical,
                                         not 1/tr(F) — ensures tr(F̂) = d]
        F(θ)  = E_x[classical Fisher at (θ, x)]   [MC average over X_subset]
        mean_θ = MC estimate over θ ∼ Uniform([-π, π]^d)

    Numerically stable form via log-sum-exp (avoids underflow on near-singular
    Fisher matrices whose determinants can approach zero):

        log(mean_θ sqrt(det(M))) = logsumexp(½ · log|det(M)|) − log(K)

    where M = I + α·F̂ and K = n_param_samples.

    Args:
        model: A ``VQC`` instance (may be unfitted). Only the encoding, ansatz,
            ``n_qubits``, and ``n_layers`` are used; trained weights are ignored
            because effective dimension measures model capacity, not a specific
            trained point.
        X: Feature matrix, shape ``(n_samples, n_features)``. A random subsample
            of ``n_data_for_fisher`` points is drawn with ``seed``.
        n_samples_list: Training-set sizes ``n`` at which to evaluate d_eff.
            Returns ``nan`` for any ``n`` where ``n / (2π log n) ≤ 1``
            (denominator log(α) ≤ 0, ill-defined). Use n ≳ 20 in practice;
            Abbas et al. report at n ∈ {1000, 5000, 10000, 50000}.
        n_param_samples: Monte Carlo θ samples from Uniform([-π, π]^d).
            Abbas et al. use 100–1000; MC std ≈ 1/√n_param_samples per cell.
        n_data_for_fisher: Data points used for E_x[F(θ)]. Full dataset is
            overkill; Abbas et al. subsample. Default 100 is a good trade-off.
        seed: RNG seed for both θ sampling and data subsampling.
        n_jobs: Parallel workers for Fisher computation (one job per θ sample).
            ``-1`` uses all CPUs.

    Returns:
        ``EffectiveDimensionResults`` with arrays of shape ``(len(n_samples_list),)``.

    Note:
        **Not safe to call from within an already-parallelized context** (e.g.
        inside a joblib-parallelized CV loop). Designed for single invocation
        post-CV on the winning configuration.

        ``OMP_NUM_THREADS`` is set to ``"1"`` before dispatching workers
        (same rationale as ``CrossValidator.run``).

        This implementation only differentiates w.r.t. ansatz parameters.
        Encodings with trainable parameters are not supported (an assertion
        guards against this). All VQC encodings in this study have zero
        trainable parameters.
    """
    assert model.encoding.n_params(model.n_qubits) == 0, (
        "compute_effective_dimension only supports encodings with no trainable "
        "parameters. The encoding must be purely data-driven."
    )

    n_params = model.ansatz.n_params(model.n_qubits, model.n_layers)
    param_shape = model.ansatz.init_params(model.n_qubits, model.n_layers, seed=0).shape

    encoding = model.encoding
    ansatz = model.ansatz
    n_qubits = model.n_qubits

    rng = np.random.default_rng(seed)

    # Sample θ uniformly from [-π, π]^d (Abbas et al. prior)
    thetas = rng.uniform(-np.pi, np.pi, size=(n_param_samples, n_params))

    # Subsample data for Fisher estimation
    n_sub = min(n_data_for_fisher, len(X))
    sub_idx = rng.choice(len(X), size=n_sub, replace=False)
    X_sub = X[sub_idx]

    # Compute Fisher matrices — parallelized over θ samples
    _prev_omp = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        fisher_matrices: list[np.ndarray] = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            pre_dispatch="2*n_jobs",
            timeout=1800,
            verbose=10,
        )(
            delayed(_fisher_one_theta)(
                theta, param_shape, X_sub, encoding, ansatz, n_qubits
            )
            for theta in thetas
        )
    finally:
        if _prev_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = _prev_omp

    # Trace-normalize: F̂(θ) = F(θ) · d / tr(F(θ))
    # Factor d ensures tr(F̂) = d (not 1). Abbas et al. eq. 4.
    I_d = np.eye(n_params)
    normalised: list[np.ndarray] = []
    for F in fisher_matrices:
        tr = np.trace(F)
        if tr > 1e-10:
            normalised.append(F * (n_params / tr))
        else:
            # Near-zero Fisher: circuit output insensitive to θ here.
            # det(I + 0) = 1  →  contributes 0 to log-sum (neutral term).
            normalised.append(np.zeros((n_params, n_params)))

    # Compute d_eff for each n
    effective_dims: list[float] = []
    for n in n_samples_list:
        alpha = n / (2.0 * np.pi * np.log(n))
        if alpha <= 1.0:
            effective_dims.append(float("nan"))
            continue
        log_alpha = np.log(alpha)

        # log|det(I_d + α·F̂_k)| via slogdet (numerically stable)
        half_log_dets: list[float] = []
        n_invalid = 0
        for F_hat in normalised:
            M = I_d + alpha * F_hat
            sign, log_abs_det = np.linalg.slogdet(M)
            if sign > 0:
                half_log_dets.append(0.5 * log_abs_det)
            else:
                # Non-PSD M should not occur (α > 0, F̂ PSD → M PSD).
                # If it does, skip this sample and warn.
                n_invalid += 1

        if n_invalid > 0:
            warnings.warn(
                f"slogdet returned non-positive sign for {n_invalid} / "
                f"{n_param_samples} θ samples at n={n}. "
                "These samples are excluded from the mean.",
                RuntimeWarning,
                stacklevel=2,
            )

        if not half_log_dets:
            effective_dims.append(float("nan"))
            continue

        # log(mean_θ sqrt(det(M))) = logsumexp(½ log|det|) − log(K_valid)
        log_mean_sqrt_det = float(logsumexp(half_log_dets)) - np.log(len(half_log_dets))
        effective_dims.append(2.0 * log_mean_sqrt_det / log_alpha)

    effective_dims_arr = np.array(effective_dims, dtype=float)
    return EffectiveDimensionResults(
        n_samples=n_samples_list,
        effective_dims=effective_dims_arr,
        normalized_eds=effective_dims_arr / n_params,
        n_params=n_params,
    )
