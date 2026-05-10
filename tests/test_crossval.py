"""Tests for qml_classifier.evaluation.crossval.CrossValidator."""

import os

import numpy as np
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from qml_classifier.evaluation.crossval import CVResults, CrossValidator
from qml_classifier.models.base import BaseClassifier
from qml_classifier.utils.seeding import derive_seed


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_data():
    """Balanced binary classification set, 20 samples × 4 features."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, np.pi, size=(20, 4))
    y = (X[:, 0] > X[:, 0].mean()).astype(int)
    return X, y


def _simple_preprocessor_factory() -> Pipeline:
    return Pipeline([("scaler", StandardScaler())])


class _MockClassifier(BaseClassifier):
    """Trivial classifier for structural tests — never uses training data."""

    def __init__(self) -> None:
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_MockClassifier":
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Vary per sample so roc_auc_score never sees a constant y_score.
        n = len(X)
        p1 = np.linspace(0.1, 0.45, n)
        return np.column_stack([1.0 - p1, p1])

    @property
    def is_fitted(self) -> bool:
        return self._fitted


def _replay_folds(cv: CrossValidator, X: np.ndarray, y: np.ndarray):
    """Replicate CrossValidator's fold generation for test verification."""
    folds = []
    for outer_idx in range(cv.n_outer_seeds):
        fold_seed = derive_seed(cv.random_state, outer_idx)
        rskf = RepeatedStratifiedKFold(
            n_splits=cv.n_splits,
            n_repeats=cv.n_repeats,
            random_state=fold_seed,
        )
        for train_idx, test_idx in rskf.split(X, y):
            folds.append((train_idx, test_idx))
    return folds


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"n_splits": 1}, "n_splits"),
        ({"n_repeats": 0}, "n_repeats"),
        ({"n_outer_seeds": 0}, "n_outer_seeds"),
        ({"random_state": -1}, "random_state"),
    ],
)
def test_crossval_validates_constructor_args(kwargs, match):
    base = dict(n_splits=2, n_repeats=1, n_outer_seeds=1, random_state=0)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        CrossValidator(**base)


# ---------------------------------------------------------------------------
# Fold count
# ---------------------------------------------------------------------------


def test_crossval_returns_correct_shape(synthetic_data):
    """n_outer_seeds=2, n_splits=3, n_repeats=2 → 2×3×2 = 12 folds."""
    X, y = synthetic_data
    cv = CrossValidator(n_splits=3, n_repeats=2, n_outer_seeds=2, random_state=0)
    results = cv.run(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_simple_preprocessor_factory,
        n_jobs=1,
    )
    assert len(results.fold_metrics) == 12


# ---------------------------------------------------------------------------
# Stratification
# ---------------------------------------------------------------------------


def test_crossval_stratification(synthetic_data):
    """Class proportions in each test fold ≈ overall class proportions."""
    X, y = synthetic_data
    overall_pos = y.mean()

    cv = CrossValidator(n_splits=5, n_repeats=1, n_outer_seeds=1, random_state=0)
    for train_idx, test_idx in _replay_folds(cv, X, y):
        fold_pos = y[test_idx].mean()
        assert abs(fold_pos - overall_pos) <= 0.20, (
            f"Fold positive rate {fold_pos:.2f} deviates too much from "
            f"overall {overall_pos:.2f}"
        )


# ---------------------------------------------------------------------------
# No overlap
# ---------------------------------------------------------------------------


def test_crossval_no_overlap(synthetic_data):
    """No sample index appears in both train and test of the same fold."""
    X, y = synthetic_data
    n = len(X)

    cv = CrossValidator(n_splits=5, n_repeats=1, n_outer_seeds=2, random_state=0)
    for train_idx, test_idx in _replay_folds(cv, X, y):
        train_set = set(train_idx.tolist())
        test_set = set(test_idx.tolist())
        assert train_set.isdisjoint(test_set), "Sample found in both train and test"
        assert train_set | test_set == set(range(n)), "Not all samples covered"


# ---------------------------------------------------------------------------
# No leakage
# ---------------------------------------------------------------------------


def test_crossval_no_leakage(synthetic_data):
    """Preprocessor is fit only on training fold, not on the full dataset.

    Approach: inject a StandardScaler subclass that records the data passed
    to fit_transform. After the run, compare each scaler's mean_ against the
    manually-computed mean of its specific training fold. If there were
    leakage, mean_ would equal X.mean(axis=0) (full-dataset mean) instead.
    """
    X, y = synthetic_data  # shape (20, 4), random values — fold means differ
    captures: list[tuple[object, np.ndarray]] = []

    class CapturingScaler(StandardScaler):
        def fit_transform(self, X_in, y_in=None, **kwargs):
            result = super().fit_transform(X_in, y_in, **kwargs)
            captures.append((self, X_in.copy()))
            return result

    def preprocessor_factory():
        return Pipeline([("scaler", CapturingScaler())])

    cv = CrossValidator(n_splits=2, n_repeats=1, n_outer_seeds=1, random_state=0)
    cv.run(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=preprocessor_factory,
        n_jobs=1,  # sequential so scaler order matches fold order
    )

    # Independently reconstruct the same fold splits
    expected_train_means = [
        X[train_idx].mean(axis=0)
        for train_idx, _ in _replay_folds(cv, X, y)
    ]

    assert len(captures) == len(expected_train_means) == 2

    full_dataset_mean = X.mean(axis=0)
    for (scaler, _), expected_mean in zip(captures, expected_train_means):
        # Positive assertion: scaler saw only this fold's training data
        np.testing.assert_allclose(
            scaler.mean_, expected_mean, rtol=1e-10,  # type: ignore[attr-defined]
            err_msg="Scaler mean does not match training fold mean — leakage?",
        )
        # Negative assertion: scaler did NOT see the full dataset
        assert not np.allclose(scaler.mean_, full_dataset_mean), (  # type: ignore[attr-defined]
            "Scaler mean equals full-dataset mean — preprocessor was fit on all data."
        )


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_crossval_reproducibility(synthetic_data):
    """Same CrossValidator config + same data → identical fold_metrics."""
    X, y = synthetic_data
    cv = CrossValidator(n_splits=2, n_repeats=1, n_outer_seeds=2, random_state=0)
    kwargs = dict(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_simple_preprocessor_factory,
        n_jobs=1,
    )
    r1 = cv.run(**kwargs)
    r2 = cv.run(**kwargs)
    assert r1.fold_metrics == r2.fold_metrics


# ---------------------------------------------------------------------------
# Model factory called fresh per fold
# ---------------------------------------------------------------------------


def test_crossval_model_called_fresh_per_fold(synthetic_data):
    """model_factory is invoked exactly once per fold, not once total."""
    X, y = synthetic_data
    call_count: list[int] = []

    def counting_factory():
        call_count.append(1)
        return _MockClassifier()

    cv = CrossValidator(n_splits=2, n_repeats=1, n_outer_seeds=1, random_state=0)
    cv.run(
        model_factory=counting_factory,
        X=X,
        y=y,
        preprocessor_factory=_simple_preprocessor_factory,
        n_jobs=1,
    )
    # 1 outer_seed × 2 splits × 1 repeat = 2 folds → factory called 2×
    assert len(call_count) == 2


# ---------------------------------------------------------------------------
# OMP_NUM_THREADS=1 in workers
# ---------------------------------------------------------------------------


def test_crossval_workers_use_single_thread_omp(synthetic_data):
    """model_factory sees OMP_NUM_THREADS='1' during run() execution.

    CrossValidator.run() must set OMP_NUM_THREADS='1' before dispatching
    workers so lightning.qubit and joblib don't contend for threads.
    After run() completes, the env var must be restored to its prior value.
    """
    X, y = synthetic_data
    captured_omp: list[str | None] = []

    def capturing_factory():
        captured_omp.append(os.environ.get("OMP_NUM_THREADS"))
        return _MockClassifier()

    prev_omp = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "4"  # something other than '1'

    cv = CrossValidator(n_splits=2, n_repeats=1, n_outer_seeds=1, random_state=0)
    cv.run(
        model_factory=capturing_factory,
        X=X,
        y=y,
        preprocessor_factory=_simple_preprocessor_factory,
        n_jobs=1,
    )

    # Factory must have seen '1' during the run
    assert len(captured_omp) > 0
    assert all(v == "1" for v in captured_omp), (
        f"Expected OMP_NUM_THREADS='1' in workers, got: {captured_omp}"
    )

    # CrossValidator must restore the env var after run() completes
    assert os.environ.get("OMP_NUM_THREADS") == "4"

    # Cleanup
    if prev_omp is None:
        os.environ.pop("OMP_NUM_THREADS", None)
    else:
        os.environ["OMP_NUM_THREADS"] = prev_omp


# ---------------------------------------------------------------------------
# CVResults aggregation
# ---------------------------------------------------------------------------


def test_crossval_mean_std_keys(synthetic_data):
    """CVResults.mean and .std cover all four metric keys."""
    X, y = synthetic_data
    cv = CrossValidator(n_splits=2, n_repeats=1, n_outer_seeds=1, random_state=0)
    results = cv.run(
        model_factory=_MockClassifier,
        X=X,
        y=y,
        preprocessor_factory=_simple_preprocessor_factory,
        n_jobs=1,
    )
    expected_keys = {"auc_roc", "recall", "mcc", "accuracy"}
    assert set(results.mean.keys()) == expected_keys
    assert set(results.std.keys()) == expected_keys
    assert isinstance(results, CVResults)
