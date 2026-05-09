"""Tests for qml_classifier.data.preprocessing."""

import math

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from qml_classifier.data.loader import load_breast_cancer_data, make_holdout_split
from qml_classifier.data.preprocessing import BreastCancerPreprocessor


@pytest.fixture(scope="module")
def split_data():
    """Reusable (X_all, X_train, X_test, y_train, y_test) for seed=0."""
    X, y = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = make_holdout_split(X, y, seed=0)
    return X, X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# No-leakage — the mandatory test
# ---------------------------------------------------------------------------


def test_preprocessing_no_leakage(split_data):
    """StandardScaler must be fitted on X_train only.

    Asserts that the stored mean equals X_train.mean(axis=0) and differs
    from X_all.mean(axis=0). If anyone passes all data to fit(), the scaler's
    stored mean will betray it.
    """
    X_all, X_train, _, _, _ = split_data
    preprocessor = BreastCancerPreprocessor(n_components=4, seed=0)
    preprocessor.fit(X_train)

    fitted_mean = preprocessor.pipeline_.named_steps["standard_scaler"].mean_

    np.testing.assert_array_almost_equal(
        fitted_mean, X_train.mean(axis=0),
        err_msg="Scaler mean does not match X_train mean — fit() may not have received X_train",
    )
    assert not np.allclose(fitted_mean, X_all.mean(axis=0)), (
        "Scaler mean matches full-dataset mean — fit() was likely called on all data (leakage)"
    )


# ---------------------------------------------------------------------------
# Output range and shape
# ---------------------------------------------------------------------------


def test_preprocessing_output_range_train(split_data):
    """Transformed training values must lie in [0, π] to within float64 rounding.

    MinMaxScaler maps training extremes to 0 and π in exact arithmetic; float64
    rounding produces errors of ~4e-16 (2 ULPs). TOLERANCE = 1e-9 is ~1e6×
    tighter than a real misconfiguration (e.g. feature_range=(0, 2π) would
    shift the upper bound by ~3.14) while absorbing unavoidable rounding.
    """
    TOLERANCE = 1e-9
    _, X_train, _, _, _ = split_data
    X_out = BreastCancerPreprocessor(n_components=4, seed=0).fit_transform(X_train)
    assert X_out.min() >= 0.0 - TOLERANCE
    assert X_out.max() <= math.pi + TOLERANCE


def test_preprocessing_output_shape_4(split_data):
    _, X_train, _, _, _ = split_data
    X_out = BreastCancerPreprocessor(n_components=4, seed=0).fit_transform(X_train)
    assert X_out.shape == (len(X_train), 4)


def test_preprocessing_output_shape_7(split_data):
    _, X_train, _, _, _ = split_data
    X_out = BreastCancerPreprocessor(n_components=7, seed=0).fit_transform(X_train)
    assert X_out.shape == (len(X_train), 7)


# ---------------------------------------------------------------------------
# Test-set extrapolation — documents intended behaviour
# ---------------------------------------------------------------------------


def test_preprocessing_test_set_out_of_range_not_clipped(split_data):
    """MinMaxScaler must NOT clip: values outside the training range must map
    outside [0, π].

    This test uses a synthetic extreme sample (100× the training max per
    feature) to guarantee an out-of-range input regardless of the random
    split. If this test fails, someone likely added clip=True to MinMaxScaler,
    which would silently mask the fact that the scaler was fitted on training
    data — a leakage-obscuring change.
    """
    _, X_train, _, _, _ = split_data
    preprocessor = BreastCancerPreprocessor(n_components=4, seed=0)
    preprocessor.fit(X_train)

    X_extreme = (X_train.max(axis=0) * 100)[np.newaxis, :]  # shape (1, 30)
    X_out = preprocessor.transform(X_extreme)

    assert X_out.max() > math.pi, (
        "Expected a transformed value > π for an extreme out-of-training-range input; "
        "MinMaxScaler may have been configured to clip, which masks leakage"
    )


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_preprocessing_reproducible_pca(split_data):
    """Same seed → identical PCA components across independent instances."""
    _, X_train, _, _, _ = split_data
    p1 = BreastCancerPreprocessor(n_components=4, seed=42)
    p2 = BreastCancerPreprocessor(n_components=4, seed=42)
    p1.fit(X_train)
    p2.fit(X_train)
    np.testing.assert_array_equal(
        p1.pipeline_.named_steps["pca"].components_,
        p2.pipeline_.named_steps["pca"].components_,
    )


# ---------------------------------------------------------------------------
# Error handling and guards
# ---------------------------------------------------------------------------


def test_preprocessing_transform_before_fit_raises():
    X, _ = load_breast_cancer_data()
    with pytest.raises(NotFittedError):
        BreastCancerPreprocessor(n_components=4).transform(X)


def test_preprocessing_pipeline_property_before_fit_raises():
    with pytest.raises(NotFittedError):
        _ = BreastCancerPreprocessor(n_components=4).pipeline_


def test_preprocessing_rejects_n_components_zero():
    with pytest.raises(ValueError, match="n_components"):
        BreastCancerPreprocessor(n_components=0)


def test_preprocessing_rejects_n_components_negative():
    with pytest.raises(ValueError, match="n_components"):
        BreastCancerPreprocessor(n_components=-3)


# ---------------------------------------------------------------------------
# is_fitted property
# ---------------------------------------------------------------------------


def test_fit_transform_equals_fit_then_transform(split_data):
    """fit_transform(X) must be identical to fit(X).transform(X)."""
    _, X_train, _, _, _ = split_data
    p1 = BreastCancerPreprocessor(n_components=4, seed=0)
    p2 = BreastCancerPreprocessor(n_components=4, seed=0)
    np.testing.assert_array_equal(p1.fit_transform(X_train), p2.fit(X_train).transform(X_train))


def test_is_fitted_false_before_fit():
    assert BreastCancerPreprocessor(n_components=4).is_fitted is False


def test_is_fitted_true_after_fit(split_data):
    _, X_train, _, _, _ = split_data
    p = BreastCancerPreprocessor(n_components=4, seed=0)
    p.fit(X_train)
    assert p.is_fitted is True
