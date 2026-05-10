"""Abstract base class for classifiers — sklearn-like fit/predict/predict_proba contract."""

from abc import ABC, abstractmethod

import numpy as np


class BaseClassifier(ABC):
    """Sklearn-like contract for binary classifiers in this project.

    Every classifier (VQC, ClassicalNN, ClassicalSVM) must implement these
    three methods. This is the abstraction that lets the cross-validation
    loop be model-agnostic — switching VQC for a classical baseline is a
    config change, not a code change.

    Convention:
        - Labels y are integers in {0, 1} with 1 = malignant (positive class).
        - ``predict_proba`` returns shape ``(n_samples, 2)`` with column 0
          = P(benign) and column 1 = P(malignant), matching sklearn.
        - ``predict`` returns shape ``(n_samples,)`` with int labels.
        - ``fit`` returns ``self`` for method chaining.
        - Implementations should raise ``sklearn.exceptions.NotFittedError``
          when ``predict``/``predict_proba`` is called before ``fit``.
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseClassifier":
        """Fit the model to training data.

        Args:
            X: Training features, shape ``(n_samples, n_features)``.
            y: Training labels, shape ``(n_samples,)``, int with 1 = malignant.

        Returns:
            self, for method chaining.
        """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Args:
            X: Features, shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray of shape ``(n_samples,)``, dtype int (0=benign, 1=malignant).
        """

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Args:
            X: Features, shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray of shape ``(n_samples, 2)``: column 0 = P(benign),
            column 1 = P(malignant). Matches sklearn's convention so
            ``roc_auc_score(y, proba[:, 1])`` works uniformly.
        """
