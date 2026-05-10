"""Tests for qml_classifier.evaluation.metrics.compute_metrics."""

import warnings

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)

from qml_classifier.evaluation.metrics import compute_metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _proba_from_pred(y_pred: np.ndarray) -> np.ndarray:
    """Trivial hard-threshold proba: predicted 1 → 0.9, predicted 0 → 0.1."""
    return np.where(y_pred == 1, 0.9, 0.1).astype(float)


# ---------------------------------------------------------------------------
# Correctness against sklearn on hand-constructed inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "y_true,y_pred",
    [
        # mixed correct/incorrect
        (np.array([0, 1, 1, 0, 1]), np.array([0, 1, 0, 0, 1])),
        # all malignant true
        (np.array([1, 1, 0, 0, 1, 0]), np.array([1, 0, 1, 0, 1, 0])),
        # single error
        (np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])),
    ],
)
def test_metrics_match_sklearn(y_true, y_pred):
    y_proba = _proba_from_pred(y_pred)
    result = compute_metrics(y_true, y_pred, y_proba)

    assert result["auc_roc"] == pytest.approx(roc_auc_score(y_true, y_proba))
    assert result["recall"] == pytest.approx(recall_score(y_true, y_pred, zero_division=0))
    assert result["mcc"] == pytest.approx(matthews_corrcoef(y_true, y_pred))
    assert result["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))


def test_metrics_all_correct():
    y = np.array([0, 1, 1, 0, 1])
    result = compute_metrics(y, y, _proba_from_pred(y))
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["mcc"] == pytest.approx(1.0)
    assert result["auc_roc"] == pytest.approx(1.0)


def test_metrics_all_wrong():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1])
    # Proba opposite of true: class 0 gets high proba of 1
    y_proba = _proba_from_pred(y_pred)
    result = compute_metrics(y_true, y_pred, y_proba)
    assert result["accuracy"] == pytest.approx(0.0)
    assert result["recall"] == pytest.approx(0.0)
    assert result["mcc"] == pytest.approx(-1.0)
    assert result["auc_roc"] == pytest.approx(0.0)


def test_metrics_random_predictions_auc_near_half():
    """Random classifier on 100-sample balanced set → AUC ≈ 0.5."""
    rng = np.random.default_rng(42)
    n = 100
    y_true = np.array([0] * (n // 2) + [1] * (n // 2))
    y_proba = rng.uniform(0.0, 1.0, size=n)
    y_pred = (y_proba >= 0.5).astype(int)
    result = compute_metrics(y_true, y_pred, y_proba)
    assert abs(result["auc_roc"] - 0.5) < 0.15


# ---------------------------------------------------------------------------
# Edge case: single-class fold
# ---------------------------------------------------------------------------


def test_metrics_single_class_auc_is_nan():
    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([1, 1, 0, 1])
    y_proba = _proba_from_pred(y_pred)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = compute_metrics(y_true, y_pred, y_proba)

    assert np.isnan(result["auc_roc"])
    assert any(issubclass(warning.category, RuntimeWarning) for warning in w)


def test_metrics_single_class_other_metrics_still_computed():
    """Other metrics are well-defined even when AUC is not."""
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 0, 1])
    y_proba = _proba_from_pred(y_pred)

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = compute_metrics(y_true, y_pred, y_proba)

    assert np.isnan(result["auc_roc"])
    assert result["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert "recall" in result
    assert "mcc" in result


# ---------------------------------------------------------------------------
# Return type contract
# ---------------------------------------------------------------------------


def test_metrics_return_type():
    y = np.array([0, 1, 0, 1])
    result = compute_metrics(y, y, _proba_from_pred(y))
    assert isinstance(result, dict)
    assert set(result.keys()) == {"auc_roc", "recall", "mcc", "accuracy"}
    for v in result.values():
        assert isinstance(v, float)
