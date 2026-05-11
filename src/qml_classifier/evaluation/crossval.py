"""Cross-validation engine for the QML evaluation protocol.

The design has two hard invariants:
  1. No data leakage — preprocessors are fit only on each fold's training data.
  2. OMP_NUM_THREADS=1 in workers — prevents lightning.qubit's OpenMP threads
     from contending with joblib's worker processes (decision_log §7).
"""

import os
from dataclasses import dataclass
from typing import Callable

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from qml_classifier.evaluation.metrics import compute_metrics
from qml_classifier.models.base import BaseClassifier
from qml_classifier.utils.seeding import derive_seed


@dataclass
class CVResults:
    """Aggregated cross-validation results.

    Attributes:
        fold_metrics: One metric dict per executed fold. Length is
            ``n_outer_seeds × n_splits × n_repeats``.
        mean: Per-metric mean across all folds (NaN-excluded).
        std: Per-metric standard deviation across all folds (NaN-excluded).
    """

    fold_metrics: list[dict[str, float]]
    mean: dict[str, float]
    std: dict[str, float]


def _run_fold(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], BaseClassifier],
    preprocessor_factory: Callable[[], Pipeline],
) -> dict[str, float]:
    """Execute one fold: fit preprocessor + model on train, evaluate on test.

    Both factories are called here so each fold gets fresh, unfitted instances —
    no fitted state ever crosses fold boundaries.
    """
    preprocessor = preprocessor_factory()
    X_train = preprocessor.fit_transform(X[train_idx])
    X_test = preprocessor.transform(X[test_idx])

    model = model_factory()
    model.fit(X_train, y[train_idx])

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return compute_metrics(y[test_idx], y_pred, y_proba)


class CrossValidator:
    """Repeated stratified K-fold cross-validator for the QML evaluation protocol.

    Runs ``n_outer_seeds`` independent RepeatedStratifiedKFold sweeps, each
    driven by a seed derived from ``random_state`` via ``derive_seed``. Each
    fold receives fresh preprocessor and model instances from their respective
    factory callables, making data leakage structurally impossible.

    This class does **not** perform hyperparameter tuning. Per decision_log §9,
    tuning for the SVM baseline belongs inside the model factory (wrapped in
    ``GridSearchCV``), not here. CrossValidator is agnostic to model class.

    Args:
        n_splits: Number of stratified folds per repetition (K).
        n_repeats: Number of repetitions per outer seed.
        n_outer_seeds: Number of independent outer seeds.
        random_state: Base seed for all derived fold seeds.

    Note:
        Total fold count = ``n_outer_seeds × n_splits × n_repeats``.
        Default config (10 × 5 × 3) = 150 folds.
    """

    def __init__(
        self,
        n_splits: int = 5,
        n_repeats: int = 3,
        n_outer_seeds: int = 10,
        random_state: int = 0,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        if n_repeats < 1:
            raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")
        if n_outer_seeds < 1:
            raise ValueError(f"n_outer_seeds must be >= 1, got {n_outer_seeds}")
        if random_state < 0:
            raise ValueError(f"random_state must be >= 0, got {random_state}")

        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.n_outer_seeds = n_outer_seeds
        self.random_state = random_state

    def run(
        self,
        model_factory: Callable[[], BaseClassifier],
        X: np.ndarray,
        y: np.ndarray,
        preprocessor_factory: Callable[[], Pipeline],
        n_jobs: int = -1,
    ) -> CVResults:
        """Run the full cross-validation protocol.

        Args:
            model_factory: Zero-argument callable returning a fresh unfitted
                ``BaseClassifier``. Called once per fold inside the worker.
            X: Feature matrix, shape ``(n_samples, n_features)``. Must already
                be the training portion — the 20% hold-out split is the caller's
                responsibility (see ``experiments/run_experiment.py``).
            y: Labels, shape ``(n_samples,)``, values in {0, 1}.
            preprocessor_factory: Zero-argument callable returning a fresh
                unfitted ``sklearn.pipeline.Pipeline``. Called once per fold;
                the pipeline is fit only on that fold's training data.
            n_jobs: Number of parallel workers for ``joblib.Parallel``.
                ``-1`` uses all CPUs.

        Returns:
            ``CVResults`` with per-fold metrics and aggregated mean/std.
        """
        # lightning.qubit uses OpenMP internally. With n_jobs > 1, each joblib
        # worker also spawns OMP threads, causing contention that kills the
        # parallelism speedup. Setting OMP_NUM_THREADS=1 before spawning
        # workers ensures each worker runs a single-threaded circuit evaluator
        # and joblib parallelism is the only source of concurrency.
        _prev_omp = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = "1"

        try:
            folds: list[tuple[np.ndarray, np.ndarray]] = []
            for outer_idx in range(self.n_outer_seeds):
                fold_seed = derive_seed(self.random_state, outer_idx)
                rskf = RepeatedStratifiedKFold(
                    n_splits=self.n_splits,
                    n_repeats=self.n_repeats,
                    random_state=fold_seed,
                )
                for train_idx, test_idx in rskf.split(X, y):
                    folds.append((train_idx, test_idx))

            fold_metrics: list[dict[str, float]] = Parallel(
                n_jobs=n_jobs,
                backend="loky",
                pre_dispatch="2*n_jobs",
                timeout=1800,
                verbose=10,
            )(
                delayed(_run_fold)(
                    train_idx, test_idx, X, y,
                    model_factory, preprocessor_factory,
                )
                for train_idx, test_idx in folds
            )
        finally:
            if _prev_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = _prev_omp

        return self._aggregate(fold_metrics)

    @staticmethod
    def _aggregate(fold_metrics: list[dict[str, float]]) -> CVResults:
        """Compute mean and std across folds, excluding NaN values."""
        metric_names = list(fold_metrics[0].keys())
        mean: dict[str, float] = {}
        std: dict[str, float] = {}
        for name in metric_names:
            vals = np.array([m[name] for m in fold_metrics], dtype=float)
            finite = vals[~np.isnan(vals)]
            mean[name] = float(np.mean(finite)) if len(finite) > 0 else float("nan")
            std[name] = float(np.std(finite)) if len(finite) > 0 else float("nan")
        return CVResults(fold_metrics=fold_metrics, mean=mean, std=std)
