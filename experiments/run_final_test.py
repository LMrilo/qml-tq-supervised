"""One-time hold-out test evaluation for Config A (VQC) + RBF-SVM baseline.

Reads configs/vqc_4q_angle_hea.yaml for all hyperparameters.
Writes results/final_test_holdout.json.
Aborts if that file already exists (hold-out must be evaluated at most once).

Usage::

    python experiments/run_final_test.py [--n-jobs N]
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import f1_score, precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from qml_classifier.ansatz.hea import HardwareEfficientAnsatz
from qml_classifier.data.loader import load_breast_cancer_data, make_holdout_split
from qml_classifier.data.preprocessing import BreastCancerPreprocessor
from qml_classifier.encoding.angle import AngleEncoding
from qml_classifier.evaluation.metrics import compute_metrics
from qml_classifier.models.vqc import VQC


REPO_ROOT = Path(__file__).parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "vqc_4q_angle_hea.yaml"
OUTPUT_PATH = REPO_ROOT / "results" / "final_test_holdout.json"


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """compute_metrics plus precision and F1."""
    m = compute_metrics(y_true, y_pred, y_proba)
    m["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    m["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    return m


def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL,
        ).decode().strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL,
        ) != 0
        return sha, dirty
    except Exception:
        return "unknown", False


def run(n_jobs: int) -> None:
    if OUTPUT_PATH.exists():
        print(
            f"ERROR: {OUTPUT_PATH} already exists.\n"
            "The hold-out test set must be evaluated at most once.\n"
            "Delete the file if you intend to re-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    preproc_cfg = cfg["preprocessing"]
    vqc_params = cfg["model"]["params"]

    n_components = int(preproc_cfg["n_components"])
    pca_seed = int(preproc_cfg.get("seed", 0))

    # -----------------------------------------------------------------------
    # Data — identical 80/20 split used throughout the study
    # -----------------------------------------------------------------------
    X, y = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = make_holdout_split(
        X, y,
        test_size=float(data_cfg["test_size"]),
        seed=int(data_cfg["random_state"]),
    )
    print(f"Split: {len(y_train)} train / {len(y_test)} test  "
          f"(malignant in test: {y_test.sum()}/{len(y_test)})")

    # -----------------------------------------------------------------------
    # Preprocessing — fit on X_train only
    # -----------------------------------------------------------------------
    preprocessor = BreastCancerPreprocessor(n_components=n_components, seed=pca_seed)
    preprocessor.fit(X_train)
    X_tr = preprocessor.transform(X_train)
    X_te = preprocessor.transform(X_test)
    print(f"Preprocessing: {X_train.shape[1]} features → {n_components} PCA components")

    # -----------------------------------------------------------------------
    # VQC — Config A (4Q Angle HEA L=1), full hyperparams from YAML
    # -----------------------------------------------------------------------
    print("\nTraining VQC (Config A)...", flush=True)
    vqc = VQC(
        encoding=AngleEncoding(),
        ansatz=HardwareEfficientAnsatz(),
        n_qubits=int(vqc_params["n_qubits"]),
        n_layers=int(vqc_params["n_layers"]),
        n_epochs=int(vqc_params["n_epochs"]),
        lr=float(vqc_params["learning_rate"]),
        seed=0,
    )
    vqc.fit(X_tr, y_train)
    vqc_pred = vqc.predict(X_te)
    vqc_proba = vqc.predict_proba(X_te)[:, 1]
    vqc_metrics = _full_metrics(y_test, vqc_pred, vqc_proba)
    print("  VQC test metrics:")
    for k, v in vqc_metrics.items():
        print(f"    {k:<12} {v:.4f}")

    # -----------------------------------------------------------------------
    # RBF-SVM — 5×5 grid (matches baseline_svm.yaml), tuned on X_train
    # -----------------------------------------------------------------------
    print("\nTuning RBF-SVM (5×5 grid, cv_inner=3)...", flush=True)
    svm_param_grid = {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "gamma": [0.001, 0.01, 0.1, 1.0, "scale"],
    }
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    grid_search = GridSearchCV(
        SVC(kernel="rbf", probability=True, random_state=0),
        param_grid=svm_param_grid,
        cv=inner_cv,
        scoring="roc_auc",
        n_jobs=n_jobs,
        refit=True,
    )
    grid_search.fit(X_tr, y_train)
    best_params = grid_search.best_params_
    print(f"  Best params: C={best_params['C']}, gamma={best_params['gamma']}")
    svm_pred = grid_search.predict(X_te)
    svm_proba = grid_search.predict_proba(X_te)[:, 1]
    svm_metrics = _full_metrics(y_test, svm_pred, svm_proba)
    print("  SVM test metrics:")
    for k, v in svm_metrics.items():
        print(f"    {k:<12} {v:.4f}")

    # -----------------------------------------------------------------------
    # Summary comparison
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print(f"{'Metric':<12}  {'VQC':>8}  {'SVM':>8}")
    print("-" * 32)
    for k in vqc_metrics:
        print(f"{k:<12}  {vqc_metrics[k]:>8.4f}  {svm_metrics[k]:>8.4f}")
    print("=" * 50)

    # -----------------------------------------------------------------------
    # Write JSON
    # -----------------------------------------------------------------------
    git_sha, git_dirty = _git_info()
    output = {
        "meta": {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "git_sha": git_sha,
            "git_dirty": git_dirty,
            "config": str(CONFIG_PATH.relative_to(REPO_ROOT)),
            "note": "Hold-out test set evaluated ONCE. Do not re-run.",
        },
        "split": {
            "test_size": float(data_cfg["test_size"]),
            "seed": int(data_cfg["random_state"]),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "n_malignant_test": int(y_test.sum()),
        },
        "vqc": {
            "config": "vqc_4q_angle_hea (Config A)",
            "n_params": vqc.n_params(),
            "n_epochs": int(vqc_params["n_epochs"]),
            "lr": float(vqc_params["learning_rate"]),
            "seed": 0,
            "metrics": vqc_metrics,
        },
        "svm": {
            "kernel": "rbf",
            "param_grid": {k: [str(v) for v in vals] for k, vals in svm_param_grid.items()},
            "cv_inner": 3,
            "best_params": {k: str(v) for k, v in best_params.items()},
            "metrics": svm_metrics,
        },
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, cls=_NumpyEncoder)
    print(f"\nSaved → {OUTPUT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="Parallel workers for SVM grid search (default: all CPUs)")
    args = parser.parse_args()
    run(args.n_jobs)


if __name__ == "__main__":
    main()
