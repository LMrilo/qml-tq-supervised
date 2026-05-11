"""Tests for qml_classifier.models: BaseClassifier, VQC, ClassicalNN, ClassicalSVM."""

import pickle

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from qml_classifier.ansatz.hea import HardwareEfficientAnsatz
from qml_classifier.encoding.angle import AngleEncoding
from qml_classifier.models.base import BaseClassifier
from qml_classifier.models.classical_nn import ClassicalNN
from qml_classifier.models.classical_svm import ClassicalSVM
from qml_classifier.models.vqc import VQC


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_data():
    """Small synthetic binary classification set in [0, π], for fast tests."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, np.pi, size=(20, 4))
    # Linearly separable on PC0 — so each model can fit something meaningful
    y = (X[:, 0] > X[:, 0].mean()).astype(int)
    return X, y


@pytest.fixture
def fast_vqc():
    """A minimally-trained VQC for tests that don't need real performance."""
    return VQC(
        encoding=AngleEncoding(),
        ansatz=HardwareEfficientAnsatz(),
        n_qubits=4,
        n_layers=1,
        n_epochs=3,
        lr=0.05,
        seed=0,
    )


# ---------------------------------------------------------------------------
# BaseClassifier — ABC enforcement
# ---------------------------------------------------------------------------


def test_base_classifier_not_instantiable():
    with pytest.raises(TypeError):
        BaseClassifier()  # type: ignore[abstract]


def test_incomplete_subclass_not_instantiable():
    """Subclass missing any abstract method raises TypeError."""

    class MissingFit(BaseClassifier):
        def predict(self, X):
            return np.zeros(len(X))

        def predict_proba(self, X):
            return np.zeros((len(X), 2))

    class MissingPredict(BaseClassifier):
        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.zeros((len(X), 2))

    class MissingPredictProba(BaseClassifier):
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    for klass in (MissingFit, MissingPredict, MissingPredictProba):
        with pytest.raises(TypeError):
            klass()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# VQC — input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"n_qubits": 0}, "n_qubits"),
        ({"n_layers": 0}, "n_layers"),
        ({"n_epochs": 0}, "n_epochs"),
        ({"lr": 0.0}, "lr"),
        ({"lr": -0.1}, "lr"),
        ({"seed": -1}, "seed"),
    ],
)
def test_vqc_validates_constructor_args(kwargs, match):
    base = dict(
        encoding=AngleEncoding(),
        ansatz=HardwareEfficientAnsatz(),
        n_qubits=4,
        n_layers=1,
    )
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        VQC(**base)


# ---------------------------------------------------------------------------
# VQC — interface and contracts
# ---------------------------------------------------------------------------


def test_vqc_is_base_classifier(fast_vqc):
    assert isinstance(fast_vqc, BaseClassifier)


def test_vqc_predict_before_fit_raises(fast_vqc, synthetic_data):
    X, _ = synthetic_data
    with pytest.raises(NotFittedError):
        fast_vqc.predict(X)


def test_vqc_predict_proba_before_fit_raises(fast_vqc, synthetic_data):
    X, _ = synthetic_data
    with pytest.raises(NotFittedError):
        fast_vqc.predict_proba(X)


def test_vqc_is_fitted_state(fast_vqc, synthetic_data):
    X, y = synthetic_data
    assert fast_vqc.is_fitted is False
    fast_vqc.fit(X, y)
    assert fast_vqc.is_fitted is True


def test_vqc_fit_returns_self(fast_vqc, synthetic_data):
    X, y = synthetic_data
    out = fast_vqc.fit(X, y)
    assert out is fast_vqc


def test_vqc_n_params():
    """VQC.n_params = encoding.n_params + ansatz.n_params."""
    vqc = VQC(
        encoding=AngleEncoding(),
        ansatz=HardwareEfficientAnsatz(),
        n_qubits=4,
        n_layers=1,
    )
    # AngleEncoding contributes 0; HEA(n=4, L=1) contributes 8.
    assert vqc.n_params() == 8


# ---------------------------------------------------------------------------
# VQC — predict / predict_proba shapes and ranges
# ---------------------------------------------------------------------------


def test_vqc_predict_proba_shape_and_range(fast_vqc, synthetic_data):
    X, y = synthetic_data
    fast_vqc.fit(X, y)
    proba = fast_vqc.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert (proba >= 0.0).all()
    assert (proba <= 1.0).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_vqc_predict_shape_and_dtype(fast_vqc, synthetic_data):
    X, y = synthetic_data
    fast_vqc.fit(X, y)
    pred = fast_vqc.predict(X)
    assert pred.shape == (len(X),)
    assert np.issubdtype(pred.dtype, np.integer)
    assert set(np.unique(pred)).issubset({0, 1})


# ---------------------------------------------------------------------------
# VQC — reproducibility
# ---------------------------------------------------------------------------


def test_vqc_reproducibility_same_seed(synthetic_data):
    """Same (X, y, seed, hyperparameters) → fitted weights match to ~1e-8.

    Note on tolerance: lightning.qubit uses OpenMP threading, which makes
    summation order non-deterministic across runs at the ~1e-10 absolute
    level. This is far below float32 precision (~1e-7) and is invisible to
    the experiment's 10-seed × 15-fold aggregation protocol. For bit-exact
    reproducibility set OMP_NUM_THREADS=1 in the worker process; the
    research conclusions don't require it.
    """
    X, y = synthetic_data
    kwargs = dict(
        encoding=AngleEncoding(),
        ansatz=HardwareEfficientAnsatz(),
        n_qubits=4,
        n_layers=1,
        n_epochs=3,
        lr=0.05,
        seed=0,
    )
    v1 = VQC(**kwargs).fit(X, y)
    v2 = VQC(**kwargs).fit(X, y)
    np.testing.assert_allclose(v1._weights, v2._weights, atol=1e-8, rtol=0)


def test_vqc_different_seeds_differ(synthetic_data):
    X, y = synthetic_data
    base = dict(
        encoding=AngleEncoding(),
        ansatz=HardwareEfficientAnsatz(),
        n_qubits=4,
        n_layers=1,
        n_epochs=3,
        lr=0.05,
    )
    v1 = VQC(**base, seed=0).fit(X, y)
    v2 = VQC(**base, seed=1).fit(X, y)
    assert not np.allclose(v1._weights, v2._weights)


# ---------------------------------------------------------------------------
# VQC — picklability (multiprocessing safety)
# ---------------------------------------------------------------------------


def test_vqc_picklable_after_fit(synthetic_data):
    """Pickling a fitted VQC and unpickling reproduces predict_proba exactly."""
    X, y = synthetic_data
    vqc = VQC(
        encoding=AngleEncoding(),
        ansatz=HardwareEfficientAnsatz(),
        n_qubits=4,
        n_layers=1,
        n_epochs=3,
        lr=0.05,
        seed=0,
    ).fit(X, y)

    blob = pickle.dumps(vqc)
    restored = pickle.loads(blob)

    np.testing.assert_array_equal(vqc._weights, restored._weights)
    np.testing.assert_array_equal(vqc.predict_proba(X), restored.predict_proba(X))


# ---------------------------------------------------------------------------
# ClassicalNN — interface, validation, reproducibility
# ---------------------------------------------------------------------------


def test_classical_nn_is_base_classifier():
    nn = ClassicalNN(n_features=4, hidden_dim=2, n_epochs=5, seed=0)
    assert isinstance(nn, BaseClassifier)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"n_features": 0}, "n_features"),
        ({"hidden_dim": 0}, "hidden_dim"),
        ({"n_epochs": 0}, "n_epochs"),
        ({"lr": 0.0}, "lr"),
        ({"seed": -1}, "seed"),
    ],
)
def test_classical_nn_validates_args(kwargs, match):
    base = dict(n_features=4, hidden_dim=2)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        ClassicalNN(**base)


def test_classical_nn_n_params():
    """2*n_features + n_features*hidden + 2*hidden + 1; for n=4, h=2: 8+8+4+1=21."""
    nn = ClassicalNN(n_features=4, hidden_dim=2)
    assert nn.n_params() == 21


def test_classical_nn_predict_before_fit_raises():
    nn = ClassicalNN(n_features=4, hidden_dim=2)
    with pytest.raises(NotFittedError):
        nn.predict(np.zeros((5, 4)))


def test_classical_nn_predict_proba_shape_and_range(synthetic_data):
    X, y = synthetic_data
    nn = ClassicalNN(n_features=4, hidden_dim=2, n_epochs=10, seed=0).fit(X, y)
    proba = nn.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert (proba >= 0.0).all() and (proba <= 1.0).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_classical_nn_reproducibility_same_seed(synthetic_data):
    X, y = synthetic_data
    nn1 = ClassicalNN(n_features=4, hidden_dim=2, n_epochs=10, seed=0).fit(X, y)
    nn2 = ClassicalNN(n_features=4, hidden_dim=2, n_epochs=10, seed=0).fit(X, y)
    np.testing.assert_array_equal(nn1.predict_proba(X), nn2.predict_proba(X))


def test_classical_nn_picklable_after_fit(synthetic_data):
    X, y = synthetic_data
    nn = ClassicalNN(n_features=4, hidden_dim=2, n_epochs=10, seed=0).fit(X, y)
    restored = pickle.loads(pickle.dumps(nn))
    np.testing.assert_array_equal(nn.predict_proba(X), restored.predict_proba(X))


# ---------------------------------------------------------------------------
# ClassicalSVM — interface, validation, reproducibility
# ---------------------------------------------------------------------------


def test_classical_svm_is_base_classifier():
    assert isinstance(ClassicalSVM(), BaseClassifier)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"C": 0.0}, "C"),
        ({"C": -1.0}, "C"),
        ({"gamma": -0.1}, "gamma"),
        ({"seed": -1}, "seed"),
    ],
)
def test_classical_svm_validates_args(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ClassicalSVM(**kwargs)


def test_classical_svm_predict_before_fit_raises():
    svm = ClassicalSVM()
    with pytest.raises(NotFittedError):
        svm.predict(np.zeros((5, 4)))


def test_classical_svm_predict_proba_shape_and_range(synthetic_data):
    X, y = synthetic_data
    svm = ClassicalSVM(seed=0).fit(X, y)
    proba = svm.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert (proba >= 0.0).all() and (proba <= 1.0).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_classical_svm_reproducibility_same_seed(synthetic_data):
    X, y = synthetic_data
    s1 = ClassicalSVM(seed=0).fit(X, y)
    s2 = ClassicalSVM(seed=0).fit(X, y)
    np.testing.assert_array_equal(s1.predict_proba(X), s2.predict_proba(X))


def test_classical_svm_picklable_after_fit(synthetic_data):
    X, y = synthetic_data
    svm = ClassicalSVM(seed=0).fit(X, y)
    restored = pickle.loads(pickle.dumps(svm))
    np.testing.assert_array_equal(svm.predict_proba(X), restored.predict_proba(X))


# ---------------------------------------------------------------------------
# Cross-cutting — common interface across all model classes
# ---------------------------------------------------------------------------


def test_models_common_interface(synthetic_data):
    """All BaseClassifier subclasses expose the same fit/predict/predict_proba.

    This is the CLAUDE.md mandatory test: every model must satisfy the
    BaseClassifier contract identically, so the CV loop can treat them
    uniformly.
    """
    X, y = synthetic_data

    models: list[BaseClassifier] = [
        VQC(
            encoding=AngleEncoding(),
            ansatz=HardwareEfficientAnsatz(),
            n_qubits=4,
            n_layers=1,
            n_epochs=3,
            seed=0,
        ),
        ClassicalNN(n_features=4, hidden_dim=2, n_epochs=10, seed=0),
        ClassicalSVM(seed=0),
    ]

    for model in models:
        out = model.fit(X, y)
        assert out is model

        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert (proba >= 0.0).all() and (proba <= 1.0).all()
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

        pred = model.predict(X)
        assert pred.shape == (len(X),)
        assert np.issubdtype(pred.dtype, np.integer)
        assert set(np.unique(pred)).issubset({0, 1})


def test_models_reproducibility_across_classes(synthetic_data):
    """Same-seed reproducibility holds for every model class."""
    X, y = synthetic_data

    for build in [
        lambda: VQC(
            encoding=AngleEncoding(),
            ansatz=HardwareEfficientAnsatz(),
            n_qubits=4,
            n_layers=1,
            n_epochs=3,
            seed=0,
        ),
        lambda: ClassicalNN(n_features=4, hidden_dim=2, n_epochs=10, seed=0),
        lambda: ClassicalSVM(seed=0),
    ]:
        a = build().fit(X, y)
        b = build().fit(X, y)
        np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
