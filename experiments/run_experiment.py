"""Config-driven experiment runner: YAML config → CV results → JSON output.

Usage::

    # Run cross-validation (never touches the hold-out test set):
    python experiments/run_experiment.py --config configs/vqc_4q_angle_hea.yaml

    # Final evaluation on hold-out test set (winning config only, once):
    python experiments/run_experiment.py --config configs/vqc_4q_angle_hea.yaml --final

    # Control parallelism:
    python experiments/run_experiment.py --config configs/baseline_svm.yaml --n-jobs 8
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.svm import SVC

from qml_classifier.ansatz.hea import HardwareEfficientAnsatz
from qml_classifier.ansatz.sel import StronglyEntanglingAnsatz
from qml_classifier.data.loader import load_breast_cancer_data, make_holdout_split
from qml_classifier.data.preprocessing import BreastCancerPreprocessor
from qml_classifier.encoding.angle import AngleEncoding
from qml_classifier.encoding.iqp import IQPEncoding
from qml_classifier.evaluation.crossval import CrossValidator
from qml_classifier.evaluation.effective_dim import compute_effective_dimension
from qml_classifier.evaluation.learning_curve import compute_learning_curve
from qml_classifier.evaluation.metrics import compute_metrics
from qml_classifier.models.base import BaseClassifier
from qml_classifier.models.classical_nn import ClassicalNN
from qml_classifier.models.vqc import VQC
from qml_classifier.utils.seeding import derive_seed

# ---------------------------------------------------------------------------
# Registries — extend here to add new encoding / ansatz classes
# ---------------------------------------------------------------------------

_ENCODING_REGISTRY: dict[str, type] = {
    "angle": AngleEncoding,
    "iqp": IQPEncoding,
}

_ANSATZ_REGISTRY: dict[str, type] = {
    "hea": HardwareEfficientAnsatz,
    "sel": StronglyEntanglingAnsatz,
}

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalar and array types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class _SklearnAdapter(BaseClassifier):
    """Adapts any sklearn estimator with fit/predict/predict_proba to BaseClassifier.

    Used to wrap ``GridSearchCV(SVC(...), ...)`` so the SVM baseline passes
    through ``CrossValidator`` without special-casing.
    """

    def __init__(self, estimator: Any) -> None:
        self._est = estimator
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_SklearnAdapter":
        self._est.fit(X, y)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._est.predict(X).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._est.predict_proba(X)

    @property
    def is_fitted(self) -> bool:
        return self._fitted


def _get_git_info(repo_root: Path) -> tuple[str, bool]:
    """Return ``(short_sha, is_dirty)`` for the repo at ``repo_root``."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        dirty = (
            subprocess.call(
                ["git", "diff", "--quiet"],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
            )
            != 0
        )
        return sha, dirty
    except Exception:
        return "unknown", False


def _build_preprocessor_factory(
    n_components: int,
    pca_seed: int,
) -> Callable[[], BreastCancerPreprocessor]:
    """Return a zero-arg factory producing fresh ``BreastCancerPreprocessor`` instances."""

    def factory() -> BreastCancerPreprocessor:
        return BreastCancerPreprocessor(n_components=n_components, seed=pca_seed)

    return factory


def _build_model_factory(
    model_cfg: dict,
    model_seed: int,
    n_features: int,
) -> Callable[[], BaseClassifier]:
    """Build a zero-arg model factory from config dict + per-outer-seed model_seed.

    Args:
        model_cfg: The ``model`` section of the YAML config.
        model_seed: Per-outer-seed derived seed for the model's random state.
            For VQC/NN this controls weight initialisation; for SVM it seeds
            Platt scaling and the inner GridSearchCV.
        n_features: Input feature count after preprocessing (= n_qubits for VQC).

    Returns:
        Zero-argument callable returning a fresh unfitted ``BaseClassifier``.

    Raises:
        ValueError: If ``model_cfg["type"]`` is not in {``"vqc"``, ``"svm"``, ``"nn"``}.
        KeyError: If required keys are missing from ``model_cfg["params"]``.
    """
    mtype = model_cfg["type"]
    params = model_cfg.get("params", {})

    if mtype == "vqc":
        encoding_cls = _ENCODING_REGISTRY[params["encoding"]]
        ansatz_cls = _ANSATZ_REGISTRY[params["ansatz"]]
        n_qubits = int(params["n_qubits"])
        n_layers = int(params["n_layers"])
        n_epochs = int(params.get("n_epochs", 100))
        lr = float(params.get("learning_rate", 0.05))

        def _vqc_factory() -> BaseClassifier:
            return VQC(
                encoding=encoding_cls(),
                ansatz=ansatz_cls(),
                n_qubits=n_qubits,
                n_layers=n_layers,
                n_epochs=n_epochs,
                lr=lr,
                seed=model_seed,
            )

        return _vqc_factory

    elif mtype == "svm":
        param_grid = params["param_grid"]
        cv_inner = int(params.get("cv_inner", 3))

        def _svm_factory() -> BaseClassifier:
            inner_svc = SVC(kernel="rbf", probability=True, random_state=model_seed)
            inner_cv = StratifiedKFold(n_splits=cv_inner)
            grid = GridSearchCV(
                inner_svc,
                param_grid=param_grid,
                cv=inner_cv,
                scoring="roc_auc",
                n_jobs=1,  # outer CV is already parallelized
            )
            return _SklearnAdapter(grid)

        return _svm_factory

    elif mtype == "nn":
        hidden_dim = int(params["hidden_dim"])
        n_epochs = int(params.get("n_epochs", 200))
        lr = float(params.get("learning_rate", 0.01))

        def _nn_factory() -> BaseClassifier:
            return ClassicalNN(
                n_features=n_features,
                hidden_dim=hidden_dim,
                n_epochs=n_epochs,
                lr=lr,
                seed=model_seed,
            )

        return _nn_factory

    else:
        raise ValueError(
            f"Unknown model type: {mtype!r}. Must be one of: 'vqc', 'svm', 'nn'."
        )


def _get_n_params(model_cfg: dict, n_features: int) -> int | None:
    """Return trainable parameter count for the model, or None for SVM."""
    mtype = model_cfg["type"]
    params = model_cfg.get("params", {})

    if mtype == "vqc":
        return VQC(
            encoding=_ENCODING_REGISTRY[params["encoding"]](),
            ansatz=_ANSATZ_REGISTRY[params["ansatz"]](),
            n_qubits=int(params["n_qubits"]),
            n_layers=int(params["n_layers"]),
        ).n_params()

    elif mtype == "nn":
        return ClassicalNN(
            n_features=n_features,
            hidden_dim=int(params["hidden_dim"]),
        ).n_params()

    else:
        return None  # SVM: no fixed parameter count analogous to trainable params


def _run_fold_with_diags(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], BaseClassifier],
    preprocessor_factory: Callable,
) -> tuple[dict[str, float], dict]:
    """Run one CV fold and capture VQC training diagnostics.

    Mirrors ``CrossValidator._run_fold`` but also extracts ``_train_loss_history``,
    ``_final_gradient_norm``, and ``_epochs_to_plateau`` from the model after fitting.
    These attributes are only populated on ``VQC`` instances; for other model types
    the diagnostics dict will be empty.

    Returns:
        ``(metrics, diagnostics)`` where ``metrics`` is the standard
        ``compute_metrics`` output and ``diagnostics`` holds the per-fold
        training diagnostics (empty dict for non-VQC models).
    """
    preprocessor = preprocessor_factory()
    X_train = preprocessor.fit_transform(X[train_idx])
    X_val = preprocessor.transform(X[val_idx])

    model = model_factory()
    model.fit(X_train, y[train_idx])

    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    metrics = compute_metrics(y[val_idx], y_pred, y_proba)

    diags: dict = {}
    for attr in ("_train_loss_history", "_final_gradient_norm", "_epochs_to_plateau"):
        val = getattr(model, attr, None)
        if val is not None:
            diags[attr.lstrip("_")] = val

    return metrics, diags


def _validate_config(cfg: dict) -> None:
    """Raise ``ValueError`` for detectable config inconsistencies.

    Currently checks that VQC ``n_qubits`` equals ``preprocessing.n_components``
    (each qubit must receive exactly one encoded feature after PCA reduction).
    """
    mtype = cfg["model"]["type"]
    n_components = int(cfg["preprocessing"]["n_components"])
    if mtype == "vqc":
        n_qubits = int(cfg["model"]["params"]["n_qubits"])
        if n_qubits != n_components:
            raise ValueError(
                f"VQC n_qubits ({n_qubits}) must equal preprocessing.n_components "
                f"({n_components}): each qubit receives one encoded feature after PCA."
            )


# ---------------------------------------------------------------------------
# Main entry point (importable function + CLI wrapper)
# ---------------------------------------------------------------------------


def run_experiment(
    config_path: Path | str,
    results_dir: Path | str = Path("results"),
    n_jobs: int = -1,
    final: bool = False,
) -> Path:
    """Run one experiment from a YAML config file.

    In the default (non-final) mode, runs repeated stratified K-fold CV over
    ``n_outer_seeds`` independent seeds — varying both fold structure and model
    initialisation — and writes a JSON result to ``results_dir``. The hold-out
    test set is never touched.

    In ``final`` mode, trains one model on the full training pool and evaluates
    it once on the hold-out test set. Aborts if any ``*_final_test.json`` already
    exists in ``results_dir`` (safeguard against evaluating the test set more
    than once).

    Args:
        config_path: Path to the experiment YAML config.
        results_dir: Directory where the output JSON is written.
        n_jobs: Parallel workers for ``CrossValidator`` and other compute.
            ``-1`` uses all CPUs.
        final: If True, perform the one-time hold-out test evaluation.

    Returns:
        Path to the output JSON file.

    Raises:
        SystemExit: If ``final=True`` and a ``*_final_test.json`` already exists.
        ValueError: On config validation errors.
    """
    config_path = Path(config_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    _validate_config(cfg)

    experiment_name: str = cfg["experiment"]["name"]
    data_cfg: dict = cfg["data"]
    preproc_cfg: dict = cfg["preprocessing"]
    model_cfg: dict = cfg["model"]
    eval_cfg: dict = cfg["evaluation"]

    n_components = int(preproc_cfg["n_components"])
    pca_seed = int(preproc_cfg.get("seed", 0))
    eval_random_state = int(eval_cfg["random_state"])

    # Git provenance — two fields so a SHA alone cannot mask uncommitted changes
    repo_root = Path(__file__).parent.parent
    git_sha, git_dirty = _get_git_info(repo_root)
    experiment_meta = {
        "name": experiment_name,
        "description": cfg["experiment"].get("description", ""),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
    }

    # Load data and make the deterministic hold-out split
    X, y = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = make_holdout_split(
        X,
        y,
        test_size=float(data_cfg["test_size"]),
        seed=int(data_cfg["random_state"]),
    )
    split_info = {
        "test_size": float(data_cfg["test_size"]),
        "seed": int(data_cfg["random_state"]),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }

    # -----------------------------------------------------------------------
    # --final path: one-time hold-out test evaluation
    # -----------------------------------------------------------------------
    if final:
        existing = list(results_dir.glob("*_final_test.json"))
        if existing:
            names = [p.name for p in existing]
            print(
                f"ERROR: Final test results already exist in {results_dir}:\n"
                + "".join(f"  {n}\n" for n in names)
                + "The hold-out test set must be evaluated at most once. "
                "Delete the existing file if you intend to re-run.",
                file=sys.stderr,
            )
            sys.exit(1)

        final_seed = derive_seed(eval_random_state, 0, "final")
        preprocessor = BreastCancerPreprocessor(n_components=n_components, seed=pca_seed)
        X_tr_pp = preprocessor.fit_transform(X_train)
        X_te_pp = preprocessor.transform(X_test)

        model = _build_model_factory(model_cfg, final_seed, n_features=n_components)()
        model.fit(X_tr_pp, y_train)
        y_pred = model.predict(X_te_pp)
        y_proba = model.predict_proba(X_te_pp)[:, 1]
        test_metrics = compute_metrics(y_test, y_pred, y_proba)

        output: dict = {
            "experiment": experiment_meta,
            "config": cfg,
            "split": split_info,
            "test_metrics": test_metrics,
            "model_seed": int(final_seed),
        }
        out_path = results_dir / f"{experiment_name}_final_test.json"
        with open(out_path, "w") as fh:
            json.dump(output, fh, indent=2, cls=_NumpyEncoder)
        return out_path

    # -----------------------------------------------------------------------
    # CV path: outer loop over n_outer_seeds, each with n_splits × n_repeats folds
    # -----------------------------------------------------------------------
    n_outer_seeds = int(eval_cfg["n_outer_seeds"])
    n_splits = int(eval_cfg["n_splits"])
    n_repeats = int(eval_cfg["n_repeats"])

    preprocessor_factory = _build_preprocessor_factory(n_components, pca_seed)
    all_fold_metrics: list[dict[str, float]] = []
    all_fold_diagnostics: list[dict] = []  # populated only for VQC
    is_vqc = model_cfg["type"] == "vqc"

    for outer_idx in range(n_outer_seeds):
        # model_seed varies per outer_idx → captures training stochasticity.
        # cv_seed also varies → captures fold-structure variance independently.
        model_seed = derive_seed(eval_random_state, outer_idx)
        cv_seed = derive_seed(eval_random_state, outer_idx, "cv")
        model_factory = _build_model_factory(model_cfg, model_seed, n_features=n_components)

        if is_vqc:
            # Custom runner: mirrors CrossValidator but also returns per-fold diagnostics.
            # fold_seed matches CrossValidator(n_outer_seeds=1, random_state=cv_seed)
            # which does derive_seed(cv_seed, outer_idx=0).
            fold_seed = derive_seed(cv_seed, 0)
            rskf = RepeatedStratifiedKFold(
                n_splits=n_splits, n_repeats=n_repeats, random_state=fold_seed
            )
            folds = list(rskf.split(X_train, y_train))

            _prev_omp = os.environ.get("OMP_NUM_THREADS")
            os.environ["OMP_NUM_THREADS"] = "1"
            try:
                fold_results: list[tuple[dict, dict]] = Parallel(
                    n_jobs=n_jobs,
                    backend="loky",
                    pre_dispatch="2*n_jobs",
                    timeout=1800,
                    verbose=10,
                )(
                    delayed(_run_fold_with_diags)(
                        train_idx, val_idx, X_train, y_train,
                        model_factory, preprocessor_factory,
                    )
                    for train_idx, val_idx in folds
                )
            finally:
                if _prev_omp is None:
                    os.environ.pop("OMP_NUM_THREADS", None)
                else:
                    os.environ["OMP_NUM_THREADS"] = _prev_omp

            all_fold_metrics.extend(r[0] for r in fold_results)
            all_fold_diagnostics.extend(r[1] for r in fold_results)
        else:
            cv = CrossValidator(
                n_splits=n_splits, n_repeats=n_repeats, n_outer_seeds=1, random_state=cv_seed,
            )
            result = cv.run(
                model_factory=model_factory,
                X=X_train,
                y=y_train,
                preprocessor_factory=preprocessor_factory,
                n_jobs=n_jobs,
            )
            all_fold_metrics.extend(result.fold_metrics)

    # Aggregate over all outer seeds × folds (NaN-safe)
    metric_names = list(all_fold_metrics[0].keys())
    cv_mean = {
        k: float(np.nanmean([m[k] for m in all_fold_metrics])) for k in metric_names
    }
    cv_std = {
        k: float(np.nanstd([m[k] for m in all_fold_metrics])) for k in metric_names
    }

    cv_results_out: dict = {
        "fold_metrics": all_fold_metrics,
        "fold_diagnostics": all_fold_diagnostics if is_vqc else None,
        "mean": cv_mean,
        "std": cv_std,
        "n_params": _get_n_params(model_cfg, n_features=n_components),
    }

    # -----------------------------------------------------------------------
    # Optional learning curve
    # -----------------------------------------------------------------------
    lc_out = None
    lc_cfg = eval_cfg.get("learning_curve", {})
    if lc_cfg.get("enabled", False):
        lc_seed = derive_seed(eval_random_state, 0, "lc")
        lc_factory = _build_model_factory(model_cfg, lc_seed, n_features=n_components)
        lc_results = compute_learning_curve(
            model_factory=lc_factory,
            X=X_train,
            y=y_train,
            preprocessor_factory=preprocessor_factory,
            train_sizes=lc_cfg["train_sizes"],
            n_splits=int(lc_cfg.get("n_splits", 3)),
            n_repeats=int(lc_cfg.get("n_repeats", 1)),
            random_state=eval_random_state,
            n_jobs=n_jobs,
        )
        lc_out = {
            "train_sizes_abs": lc_results.train_sizes_abs,
            "train_scores": lc_results.train_scores,
            "val_scores": lc_results.val_scores,
            "train_mean": lc_results.train_mean,
            "train_std": lc_results.train_std,
            "val_mean": lc_results.val_mean,
            "val_std": lc_results.val_std,
        }

    # -----------------------------------------------------------------------
    # Optional effective dimension (VQC only)
    # -----------------------------------------------------------------------
    ed_out = None
    ed_cfg = eval_cfg.get("effective_dim", {})
    if ed_cfg.get("enabled", False):
        if model_cfg["type"] != "vqc":
            import warnings

            warnings.warn(
                "effective_dim is only supported for VQC models; skipping.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            vqc_params = model_cfg["params"]
            ed_vqc = VQC(
                encoding=_ENCODING_REGISTRY[vqc_params["encoding"]](),
                ansatz=_ANSATZ_REGISTRY[vqc_params["ansatz"]](),
                n_qubits=int(vqc_params["n_qubits"]),
                n_layers=int(vqc_params["n_layers"]),
            )
            ed_results = compute_effective_dimension(
                model=ed_vqc,
                X=X_train,
                n_samples_list=ed_cfg["n_samples_list"],
                n_param_samples=int(ed_cfg.get("n_param_samples", 100)),
                n_data_for_fisher=int(ed_cfg.get("n_data_for_fisher", 50)),
                seed=eval_random_state,
                n_jobs=n_jobs,
            )
            ed_out = {
                "n_samples": ed_results.n_samples,
                "effective_dims": ed_results.effective_dims,
                "normalized_eds": ed_results.normalized_eds,
                "n_params": int(ed_results.n_params),
            }

    # -----------------------------------------------------------------------
    # Write output JSON
    # -----------------------------------------------------------------------
    output = {
        "experiment": experiment_meta,
        "config": cfg,
        "split": split_info,
        "cv_results": cv_results_out,
        "learning_curve": lc_out,
        "effective_dim": ed_out,
    }
    out_path = results_dir / f"{experiment_name}.json"
    with open(out_path, "w") as fh:
        json.dump(output, fh, indent=2, cls=_NumpyEncoder)

    return out_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one QML experiment from a YAML config file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        metavar="CONFIG",
        help="Path to the experiment YAML config file.",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help=(
            "Evaluate on the held-out test set (winning config only, once). "
            "Aborts if any *_final_test.json already exists in --results-dir."
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        metavar="DIR",
        help="Directory where output JSON is written (default: results/).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        metavar="N",
        help="Parallel workers (default: -1 = all CPUs).",
    )
    args = parser.parse_args()

    run_experiment(
        config_path=args.config,
        results_dir=args.results_dir,
        n_jobs=args.n_jobs,
        final=args.final,
    )


if __name__ == "__main__":
    main()
