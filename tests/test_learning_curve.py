"""Tests for qml_classifier.evaluation.learning_curve.compute_learning_curve."""

import os

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from qml_classifier.evaluation.learning_curve import (
    LearningCurveResults,
    _subsample_indices,
    compute_learning_curve,
)
from qml_classifier.models.base import BaseClassifier


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_data():
    """Balanced 60-sample dataset (30/30) for learning-curve tests."""
    rng = np.random.default_rng(1)
    X = rng.uniform(0.0, np.pi, size=(60, 4))
    y = np.array([0] * 30 + [1] * 30)
    return X, y


@pytest.fixture(scope="module")
def large_balanced_data():
    """200-sample balanced dataset for train_sizes_abs arithmetic test."""
    rng = np.random.default_rng(2)
    X = rng.uniform(0.0, np.pi, size=(200, 4))
    y = np.array([0] * 100 + [1] * 100)
    return X, y


def _std_preprocessor_factory() -> Pipeline:
    return Pipeline([("scaler", StandardScaler())])


def _identity_preprocessor_factory() -> Pipeline:
    """Pass-through pipeline — transform(X) returns X unchanged."""
    return Pipeline([("identity", FunctionTransformer())])


class _MockClassifier(BaseClassifier):
    """Stateless classifier with varying per-sample probas to avoid AUC edge cases."""

    def __init__(self) -> None:
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_MockClassifier":
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        p1 = np.linspace(0.1, 0.45, n)
        return np.column_stack([1.0 - p1, p1])

    @property
    def is_fitted(self) -> bool:
        return self._fitted


# ---------------------------------------------------------------------------
# Output shapes and score ranges
# ---------------------------------------------------------------------------


def test_learning_curve_output_shapes(synthetic_data):
    X, y = synthetic_data
    train_sizes = [0.4, 0.7, 1.0]
    n_sizes = len(train_sizes)
    n_folds = 2 * 1  # n_splits=2, n_repeats=1

    results = compute_learning_curve(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_std_preprocessor_factory,
        train_sizes=train_sizes,
        n_splits=2,
        n_repeats=1,
        random_state=0,
        n_jobs=1,
    )
    assert isinstance(results, LearningCurveResults)
    assert results.train_sizes_abs.shape == (n_sizes,)
    assert results.train_scores.shape == (n_sizes, n_folds)
    assert results.val_scores.shape == (n_sizes, n_folds)
    assert results.train_mean.shape == (n_sizes,)
    assert results.train_std.shape == (n_sizes,)
    assert results.val_mean.shape == (n_sizes,)
    assert results.val_std.shape == (n_sizes,)


def test_learning_curve_scores_in_valid_range(synthetic_data):
    X, y = synthetic_data
    results = compute_learning_curve(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_std_preprocessor_factory,
        train_sizes=[0.5, 1.0],
        n_splits=2,
        n_repeats=1,
        random_state=0,
        n_jobs=1,
    )
    assert np.all((results.val_scores >= 0.0) | np.isnan(results.val_scores))
    assert np.all((results.val_scores <= 1.0) | np.isnan(results.val_scores))
    assert np.all((results.train_scores >= 0.0) | np.isnan(results.train_scores))
    assert np.all((results.train_scores <= 1.0) | np.isnan(results.train_scores))


def test_learning_curve_mean_std_consistent_with_arrays(synthetic_data):
    """val_mean[i] and val_std[i] must equal val_scores[i].mean/std."""
    X, y = synthetic_data
    results = compute_learning_curve(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_std_preprocessor_factory,
        train_sizes=[0.4, 0.7, 1.0],
        n_splits=2,
        n_repeats=1,
        random_state=0,
        n_jobs=1,
    )
    np.testing.assert_allclose(results.val_mean, np.nanmean(results.val_scores, axis=1))
    np.testing.assert_allclose(results.val_std, np.nanstd(results.val_scores, axis=1))
    np.testing.assert_allclose(results.train_mean, np.nanmean(results.train_scores, axis=1))
    np.testing.assert_allclose(results.train_std, np.nanstd(results.train_scores, axis=1))


# ---------------------------------------------------------------------------
# train_sizes_abs arithmetic (user-specified falsifiable check)
# ---------------------------------------------------------------------------


def test_learning_curve_train_sizes_abs_correctness(large_balanced_data):
    """200 samples, n_splits=2 → fold train size = 100.
    train_sizes=[0.2, 0.5, 1.0] → abs counts [20, 50, 100].
    """
    X, y = large_balanced_data  # 200 samples, perfectly balanced
    results = compute_learning_curve(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_std_preprocessor_factory,
        train_sizes=[0.2, 0.5, 1.0],
        n_splits=2,
        n_repeats=1,
        random_state=0,
        n_jobs=1,
    )
    # With n_splits=2 and 200 balanced samples, each fold's training set = 100
    np.testing.assert_array_equal(results.train_sizes_abs, [20, 50, 100])


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_learning_curve_reproducibility(synthetic_data):
    """Same random_state + same factories → identical LearningCurveResults."""
    X, y = synthetic_data
    kwargs = dict(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_std_preprocessor_factory,
        train_sizes=[0.4, 0.7, 1.0],
        n_splits=2,
        n_repeats=1,
        random_state=0,
        n_jobs=1,
    )
    r1 = compute_learning_curve(**kwargs)
    r2 = compute_learning_curve(**kwargs)
    np.testing.assert_array_equal(r1.train_sizes_abs, r2.train_sizes_abs)
    np.testing.assert_allclose(r1.train_scores, r2.train_scores)
    np.testing.assert_allclose(r1.val_scores, r2.val_scores)


# ---------------------------------------------------------------------------
# Val set fixed within fold across all training sizes
# ---------------------------------------------------------------------------


def test_learning_curve_val_set_fixed_within_fold(synthetic_data):
    """The validation set for a given fold must be identical across all training sizes.

    Approach: use an identity (no-op) preprocessor so that ``predict_proba``
    receives the raw ``X[val_idx]`` without transformation.  Each model
    instance records its second ``predict_proba`` call (the val call — the
    first call is on the training subset, which changes with size).  Within
    a fold, all captured val arrays must be exactly equal.
    """
    X, y = synthetic_data
    val_captures: list[np.ndarray] = []

    class RecordingMock(_MockClassifier):
        def __init__(self) -> None:
            super().__init__()
            self._n_calls = 0

        def predict_proba(self, X_in: np.ndarray) -> np.ndarray:
            self._n_calls += 1
            if self._n_calls == 2:  # second call = val evaluation
                val_captures.append(X_in.copy())
            return super().predict_proba(X_in)

    train_sizes = [0.4, 0.7, 1.0]
    n_sizes = len(train_sizes)
    n_splits, n_repeats = 2, 1
    n_folds = n_splits * n_repeats

    compute_learning_curve(
        model_factory=RecordingMock,
        X=X,
        y=y,
        preprocessor_factory=_identity_preprocessor_factory,  # no-op: X passes through
        train_sizes=train_sizes,
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=0,
        n_jobs=1,  # sequential to preserve (fold, size) ordering
    )

    assert len(val_captures) == n_folds * n_sizes, (
        f"Expected {n_folds * n_sizes} val captures, got {len(val_captures)}"
    )

    # Jobs run in order: (fold=0,size=0), (fold=0,size=1), ..., (fold=1,size=0), ...
    for fold_idx in range(n_folds):
        fold_vals = val_captures[fold_idx * n_sizes : (fold_idx + 1) * n_sizes]
        for i in range(1, n_sizes):
            np.testing.assert_array_equal(
                fold_vals[0],
                fold_vals[i],
                err_msg=(
                    f"Val set changed between size 0 and size {i} in fold {fold_idx} "
                    f"— val_idx is not fixed across training sizes."
                ),
            )


# ---------------------------------------------------------------------------
# _subsample_indices edge cases
# ---------------------------------------------------------------------------


def test_subsample_full_size_returns_all_indices():
    """n_sub == len(train_idx) → return all indices unchanged."""
    rng = np.random.default_rng(0)
    idx = np.arange(50)
    y = np.array([0] * 25 + [1] * 25)
    result = _subsample_indices(idx, y, n_sub=50, seed=0)
    np.testing.assert_array_equal(result, idx)


def test_subsample_one_short_returns_all_indices():
    """n_sub == len(train_idx) - 1 → return all indices (StratifiedShuffleSplit
    can't stratify test_size=1 across 2 classes, so we short-circuit)."""
    idx = np.arange(50)
    y = np.array([0] * 25 + [1] * 25)
    result = _subsample_indices(idx, y, n_sub=49, seed=0)
    np.testing.assert_array_equal(result, idx)


def test_subsample_train_size_1_0_does_not_crash(synthetic_data):
    """compute_learning_curve with train_sizes=[1.0] must not raise."""
    X, y = synthetic_data
    compute_learning_curve(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_std_preprocessor_factory,
        train_sizes=[1.0],
        n_splits=2,
        n_repeats=1,
        random_state=0,
        n_jobs=1,
    )
