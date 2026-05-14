"""Compute Level-2 metrics (learning curve + effective dimension) for an
existing CV result JSON, then merge them back into that JSON.

Intended use: the CV run completed and its JSON is on disk, but the
post-CV metrics crashed before writing. This script loads the JSON,
runs only the two optional sections, and writes the merged result back.

Usage::

    python experiments/run_post_cv_only.py \
        --config configs/vqc_4q_angle_hea.yaml \
        --results-file results/vqc_4q_angle_hea.json \
        --n-jobs 14
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Make sure src/ is importable when invoked directly
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from qml_classifier.ansatz.hea import HardwareEfficientAnsatz
from qml_classifier.ansatz.sel import StronglyEntanglingAnsatz
from qml_classifier.data.loader import load_breast_cancer_data, make_holdout_split
from qml_classifier.data.preprocessing import BreastCancerPreprocessor
from qml_classifier.encoding.angle import AngleEncoding
from qml_classifier.encoding.iqp import IQPEncoding
from qml_classifier.evaluation.effective_dim import compute_effective_dimension
from qml_classifier.evaluation.learning_curve import compute_learning_curve
from qml_classifier.models.vqc import VQC
from qml_classifier.utils.seeding import derive_seed

_ENCODING_REGISTRY = {"angle": AngleEncoding, "iqp": IQPEncoding}
_ANSATZ_REGISTRY = {"hea": HardwareEfficientAnsatz, "sel": StronglyEntanglingAnsatz}


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def run(config_path: Path, results_file: Path, n_jobs: int) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    with open(results_file) as f:
        existing = json.load(f)

    data_cfg = cfg["data"]
    preproc_cfg = cfg["preprocessing"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]

    n_components = int(preproc_cfg["n_components"])
    pca_seed = int(preproc_cfg.get("seed", 0))
    eval_random_state = int(eval_cfg["random_state"])

    X, y = load_breast_cancer_data()
    X_train, _X_test, y_train, _y_test = make_holdout_split(
        X,
        y,
        test_size=float(data_cfg["test_size"]),
        seed=int(data_cfg["random_state"]),
    )

    preprocessor_factory = lambda: BreastCancerPreprocessor(
        n_components=n_components, seed=pca_seed
    )

    # -----------------------------------------------------------------------
    # Learning curve
    # -----------------------------------------------------------------------
    lc_out = None
    lc_cfg = eval_cfg.get("learning_curve", {})
    if existing.get("learning_curve") is not None:
        print("Learning curve already present in JSON — skipping.", flush=True)
    elif lc_cfg.get("enabled", False):
        print("Computing learning curve...", flush=True)
        vqc_params = model_cfg["params"]
        encoding_cls = _ENCODING_REGISTRY[vqc_params["encoding"]]
        ansatz_cls = _ANSATZ_REGISTRY[vqc_params["ansatz"]]
        lc_seed = derive_seed(eval_random_state, 0, "lc")

        def lc_factory():
            return VQC(
                encoding=encoding_cls(),
                ansatz=ansatz_cls(),
                n_qubits=int(vqc_params["n_qubits"]),
                n_layers=int(vqc_params["n_layers"]),
                n_epochs=int(vqc_params.get("n_epochs", 100)),
                lr=float(vqc_params.get("learning_rate", 0.05)),
                seed=lc_seed,
            )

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
        # Save eagerly so a later crash doesn't lose this result.
        existing["learning_curve"] = lc_out
        with open(results_file, "w") as f:
            json.dump(existing, f, indent=2, cls=_NumpyEncoder)
        print(f"  Learning curve saved to {results_file}", flush=True)

    # -----------------------------------------------------------------------
    # Effective dimension
    # -----------------------------------------------------------------------
    ed_out = None
    ed_cfg = eval_cfg.get("effective_dim", {})
    if ed_cfg.get("enabled", False) and model_cfg["type"] == "vqc":
        print("Computing effective dimension...", flush=True)
        vqc_params = model_cfg["params"]

        # compute_effective_dimension expects inputs already projected to n_qubits
        # features (it passes rows directly to the encoding). Unlike compute_learning_curve,
        # it takes no preprocessor_factory — the caller must preprocess first.
        preprocessor = preprocessor_factory()
        preprocessor.fit(X_train)
        X_train_processed = preprocessor.transform(X_train)

        ed_vqc = VQC(
            encoding=_ENCODING_REGISTRY[vqc_params["encoding"]](),
            ansatz=_ANSATZ_REGISTRY[vqc_params["ansatz"]](),
            n_qubits=int(vqc_params["n_qubits"]),
            n_layers=int(vqc_params["n_layers"]),
        )
        ed_results = compute_effective_dimension(
            model=ed_vqc,
            X=X_train_processed,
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
        # Save eagerly.
        existing["effective_dim"] = ed_out
        with open(results_file, "w") as f:
            json.dump(existing, f, indent=2, cls=_NumpyEncoder)
        print(f"  Effective dimension saved to {results_file}", flush=True)

    print(f"Done. → {results_file}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results-file", required=True, type=Path)
    parser.add_argument("--n-jobs", type=int, default=14)
    args = parser.parse_args()
    run(args.config, args.results_file, args.n_jobs)


if __name__ == "__main__":
    main()
