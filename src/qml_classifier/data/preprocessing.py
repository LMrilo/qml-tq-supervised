"""Preprocessing pipeline: StandardScaler → PCA → MinMaxScaler[0, π].

The pipeline is designed to prevent data leakage: callers must call fit()
on training data only, then call transform() separately on train and test
sets. The API enforces this through three mechanisms:

1. Separate fit() and transform() methods — no combined method that accepts
   both train and test simultaneously.
2. Runtime guard — transform() raises NotFittedError if fit() was not called.
3. Introspectable fitted state via pipeline_ — enables tests to assert that
   the scaler's stored mean matches X_train, not X_all.
"""

import math

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class BreastCancerPreprocessor:
    """Three-stage preprocessing pipeline for the Breast Cancer Wisconsin dataset.

    Applies StandardScaler → PCA(n_components) → MinMaxScaler[0, π] in sequence.
    The MinMaxScaler range [0, π] is chosen for angle encoding: it covers the full
    meaningful rotation range of Ry gates without wrapping (Ry is 2π-periodic).

    Args:
        n_components: Number of PCA components to retain. Must be >= 1.
            Decision log specifies 4 (configs A, B, D) or 7 (config C).
        seed: Random seed for PCA's randomised SVD solver. Default 0.

    Raises:
        ValueError: If ``n_components`` < 1.

    Note:
        The sklearn Pipeline is constructed inside fit(), not __init__().
        This is intentional: it ensures each fit() call starts from a clean
        unfitted state, which is required for correct repeated CV (each fold
        must fit a fresh pipeline, not re-fit a previously fitted one).
        The trade-off is that __init__ does not validate n_features; invalid
        inputs surface at fit() time via sklearn's own checks.
    """

    def __init__(self, n_components: int, seed: int = 0) -> None:
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components!r}")
        self._n_components = n_components
        self._seed = seed
        self._pipeline: Pipeline | None = None

    def fit(self, X: np.ndarray) -> "BreastCancerPreprocessor":
        """Fit the pipeline on training data only.

        Args:
            X: Training feature matrix of shape (n_samples, n_features).

        Returns:
            self, to allow method chaining.
        """
        self._pipeline = Pipeline([
            ("standard_scaler", StandardScaler()),
            ("pca", PCA(n_components=self._n_components, random_state=self._seed)),
            ("minmax_scaler", MinMaxScaler(feature_range=(0.0, math.pi))),
        ])
        self._pipeline.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted pipeline to X.

        Training values are guaranteed to lie in [0, π]. Test-set values may
        fall outside this range if they are outside the training range — this
        is correct behaviour, not a bug (MinMaxScaler extrapolates without
        clipping).

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Transformed array of shape (n_samples, n_components), float64.

        Raises:
            NotFittedError: If fit() has not been called.
        """
        if self._pipeline is None:
            raise NotFittedError(
                f"{type(self).__name__} is not fitted. Call fit() before transform()."
            )
        return self._pipeline.transform(X)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit on X and return the transformed X.

        Equivalent to fit(X).transform(X). Intended for use on training data
        within a CV fold; never pass combined train+test data here.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Transformed array of shape (n_samples, n_components), float64.
        """
        return self.fit(X).transform(X)

    @property
    def is_fitted(self) -> bool:
        """True if fit() has been called, False otherwise."""
        return self._pipeline is not None

    @property
    def pipeline_(self) -> Pipeline:
        """The fitted sklearn Pipeline, available after fit().

        Named steps: ``'standard_scaler'``, ``'pca'``, ``'minmax_scaler'``.
        Exposed for test introspection (e.g. asserting scaler means match
        the training set) and downstream diagnostics.

        Raises:
            NotFittedError: If fit() has not been called.
        """
        if self._pipeline is None:
            raise NotFittedError(
                f"{type(self).__name__} is not fitted. Call fit() before accessing pipeline_."
            )
        return self._pipeline
