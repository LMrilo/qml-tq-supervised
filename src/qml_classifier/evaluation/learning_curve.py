"""Learning-curve computation for the QML evaluation report.

Protocol: for each fold, split once into train/val; train on increasing
subsets of the train portion while evaluating on the same fixed val set.
This isolates the training-size effect from validation-set variance.
Preprocessing is fit on each training subset individually — the scaling
parameters change with training set size, matching real-world behaviour.
"""

import os
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from qml_classifier.models.base import BaseClassifier
from qml_classifier.utils.seeding import derive_seed


@dataclass
class LearningCurveResults:
    """Results from a learning-curve computation.

    Attributes:
        train_sizes_abs: Absolute training-subset sizes used, shape ``(n_sizes,)``.
            Derived from the first fold's training size as the reference.
        train_scores: AUC-ROC on the training subset, shape ``(n_sizes, n_folds)``.
        val_scores: AUC-ROC on the fixed validation set, shape ``(n_sizes, n_folds)``.
        train_mean: Row-wise mean of ``train_scores``, shape ``(n_sizes,)``.
        train_std: Row-wise std of ``train_scores``, shape ``(n_sizes,)``.
        val_mean: Row-wise mean of ``val_scores``, shape ``(n_sizes,)``.
        val_std: Row-wise std of ``val_scores``, shape ``(n_sizes,)``.
    """

    train_sizes_abs: np.ndarray
    train_scores: np.ndarray
    val_scores: np.ndarray
    train_mean: np.ndarray
    train_std: np.ndarray
    val_mean: np.ndarray
    val_std: np.ndarray


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUC-ROC that returns NaN instead of raising on single-class y_true."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _subsample_indices(
    train_idx: np.ndarray,
    y_train: np.ndarray,
    n_sub: int,
    seed: int,
) -> np.ndarray:
    """Return a stratified random subsample of ``train_idx`` of size ``n_sub``."""
    if n_sub >= len(train_idx) - 1:
        return train_idx
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=seed)
    within, _ = next(sss.split(np.arange(len(train_idx)), y_train))
    return train_idx[within]


def _run_size_fold(
    sub_idx: np.ndarray,
    val_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], BaseClassifier],
    preprocessor_factory: Callable[[], Pipeline],
) -> tuple[float, float]:
    """Fit preprocessor + model on sub_idx, evaluate on val_idx.

    The preprocessor is fit only on the training subset, so its scaling
    parameters reflect the data actually available at this size point.
    The validation set is fixed (caller's responsibility) across size
    iterations to isolate the training-size effect.

    Returns:
        ``(train_auc, val_auc)`` — AUC-ROC on training subset and val set.
    """
    preprocessor = preprocessor_factory()
    X_sub = preprocessor.fit_transform(X[sub_idx])
    X_val = preprocessor.transform(X[val_idx])

    model = model_factory()
    model.fit(X_sub, y[sub_idx])

    # Train call first, val call second — order matters for the test that
    # captures predict_proba invocations to verify the fixed val-set invariant.
    train_auc = _safe_auc(y[sub_idx], model.predict_proba(X_sub)[:, 1])
    val_auc = _safe_auc(y[val_idx], model.predict_proba(X_val)[:, 1])

    return train_auc, val_auc


def compute_learning_curve(
    model_factory: Callable[[], BaseClassifier],
    X: np.ndarray,
    y: np.ndarray,
    preprocessor_factory: Callable[[], Pipeline],
    train_sizes: np.ndarray | list[float],
    n_splits: int = 5,
    n_repeats: int = 1,
    random_state: int = 0,
    n_jobs: int = -1,
) -> LearningCurveResults:
    """Compute a learning curve via repeated stratified K-fold cross-validation.

    For each fold the validation set is held fixed across all training sizes;
    only the training subset grows. This isolates the training-size effect
    from validation-set variance (standard sklearn protocol).

    Args:
        model_factory: Zero-argument callable returning a fresh unfitted
            ``BaseClassifier``. Called once per ``(fold, size)`` pair.
        X: Feature matrix, shape ``(n_samples, n_features)``. Should be the
            training portion only (hold-out test set excluded by the caller).
        y: Labels, shape ``(n_samples,)``, values in {0, 1}.
        preprocessor_factory: Zero-argument callable returning a fresh unfitted
            ``sklearn.pipeline.Pipeline``. Fit on each training subset — not
            on the full fold training set — so preprocessing reflects the
            available training size.
        train_sizes: Fractions in ``(0, 1]`` or absolute integer counts > 1,
            interpreted relative to the first fold's training-set size.
            Example: ``[0.2, 0.4, 0.6, 0.8, 1.0]``.
        n_splits: Number of stratified folds.
        n_repeats: Number of repetitions of the K-fold split.
        random_state: Seed for fold splits and subsample derivation.
        n_jobs: Parallel workers for ``joblib.Parallel``.

    Returns:
        ``LearningCurveResults`` with score arrays of shape
        ``(n_sizes, n_splits * n_repeats)`` and derived mean/std arrays.

    Note:
        ``OMP_NUM_THREADS`` is set to ``"1"`` before dispatching workers and
        restored afterwards (same rationale as ``CrossValidator.run``).
    """
    _prev_omp = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"

    try:
        rskf = RepeatedStratifiedKFold(
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=random_state,
        )
        folds: list[tuple[np.ndarray, np.ndarray]] = list(rskf.split(X, y))
        n_folds = len(folds)
        n_train_ref = len(folds[0][0])

        # Convert train_sizes to absolute counts using the reference fold size.
        sizes_abs: list[int] = []
        for s in train_sizes:
            if isinstance(s, float) and s <= 1.0:
                sizes_abs.append(max(1, int(s * n_train_ref)))
            else:
                sizes_abs.append(min(int(s), n_train_ref))
        sizes_abs_arr = np.array(sizes_abs, dtype=int)
        n_sizes = len(sizes_abs_arr)

        # Build (fold_idx, size_idx, sub_idx, val_idx) job list.
        jobs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            for size_idx, n_sub in enumerate(sizes_abs_arr):
                sub_seed = derive_seed(random_state, fold_idx, size_idx)
                sub_idx = _subsample_indices(
                    train_idx, y[train_idx], int(n_sub), sub_seed
                )
                jobs.append((fold_idx, size_idx, sub_idx, val_idx))

        results_flat: list[tuple[float, float]] = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            pre_dispatch="2*n_jobs",
            timeout=1800,
            verbose=10,
        )(
            delayed(_run_size_fold)(
                sub_idx, val_idx, X, y, model_factory, preprocessor_factory
            )
            for _, _, sub_idx, val_idx in jobs
        )
    finally:
        if _prev_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = _prev_omp

    train_scores = np.full((n_sizes, n_folds), np.nan)
    val_scores = np.full((n_sizes, n_folds), np.nan)
    for job_idx, (fold_idx, size_idx, _, _) in enumerate(jobs):
        train_scores[size_idx, fold_idx] = results_flat[job_idx][0]
        val_scores[size_idx, fold_idx] = results_flat[job_idx][1]

    return LearningCurveResults(
        train_sizes_abs=sizes_abs_arr,
        train_scores=train_scores,
        val_scores=val_scores,
        train_mean=np.nanmean(train_scores, axis=1),
        train_std=np.nanstd(train_scores, axis=1),
        val_mean=np.nanmean(val_scores, axis=1),
        val_std=np.nanstd(val_scores, axis=1),
    )
