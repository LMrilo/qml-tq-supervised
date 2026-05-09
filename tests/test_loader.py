"""Tests for qml_classifier.data.loader."""

import numpy as np
import pytest

from qml_classifier.data.loader import load_breast_cancer_data, make_holdout_split


# ---------------------------------------------------------------------------
# load_breast_cancer_data
# ---------------------------------------------------------------------------


def test_load_shape():
    X, y = load_breast_cancer_data()
    assert X.shape == (569, 30)
    assert y.shape == (569,)
    assert set(y.tolist()) == {0, 1}


def test_load_dtypes():
    X, y = load_breast_cancer_data()
    assert X.dtype == np.float64
    assert y.dtype == np.int64


def test_load_malignant_is_positive_class():
    """212 malignant samples in the dataset; confirms label remap is correct.

    sklearn encodes 0=malignant; after remapping 1=malignant the sum of y
    must equal the known malignant count of 212.
    """
    _, y = load_breast_cancer_data()
    assert int(y.sum()) == 212


# ---------------------------------------------------------------------------
# make_holdout_split
# ---------------------------------------------------------------------------


def test_holdout_split_sizes():
    X, y = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = make_holdout_split(X, y, test_size=0.2, seed=0)
    assert len(y_train) + len(y_test) == len(y)
    assert len(y_test) == pytest.approx(len(y) * 0.2, abs=2)


def test_holdout_split_stratified():
    """Class proportion in train and test must both be within 1 pp of overall."""
    X, y = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = make_holdout_split(X, y, test_size=0.2, seed=0)
    overall = y.mean()
    assert abs(y_train.mean() - overall) < 0.01
    assert abs(y_test.mean() - overall) < 0.01


def test_holdout_split_reproducible():
    X, y = load_breast_cancer_data()
    split_a = make_holdout_split(X, y, seed=7)
    split_b = make_holdout_split(X, y, seed=7)
    for a, b in zip(split_a, split_b):
        np.testing.assert_array_equal(a, b)


def test_holdout_split_different_seeds_differ():
    X, y = load_breast_cancer_data()
    _, X_test_a, _, _ = make_holdout_split(X, y, seed=0)
    _, X_test_b, _, _ = make_holdout_split(X, y, seed=1)
    assert not np.array_equal(X_test_a, X_test_b)


def test_holdout_split_no_overlap():
    """No sample may appear in both train and test.

    Note: overlap detection uses row-value fingerprints, which is valid
    because Breast Cancer Wisconsin has no duplicate rows. An index-based
    approach (tracking original row indices through the split) would be
    more robust if this test were adapted to another dataset.
    """
    X, y = load_breast_cancer_data()
    X_train, X_test, _, _ = make_holdout_split(X, y, seed=0)
    train_rows = {tuple(row) for row in X_train.tolist()}
    test_rows = {tuple(row) for row in X_test.tolist()}
    assert train_rows.isdisjoint(test_rows)


def test_holdout_split_rejects_bad_test_size():
    X, y = load_breast_cancer_data()
    with pytest.raises(ValueError, match="test_size"):
        make_holdout_split(X, y, test_size=0.0)
    with pytest.raises(ValueError, match="test_size"):
        make_holdout_split(X, y, test_size=1.5)
    with pytest.raises(ValueError, match="test_size"):
        make_holdout_split(X, y, test_size=-0.5)


def test_holdout_split_rejects_negative_seed():
    X, y = load_breast_cancer_data()
    with pytest.raises(ValueError, match="non-negative"):
        make_holdout_split(X, y, seed=-1)
