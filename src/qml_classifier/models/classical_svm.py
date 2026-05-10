"""Classical RBF-SVM baseline — wraps sklearn's SVC with the BaseClassifier interface."""

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.svm import SVC

from qml_classifier.models.base import BaseClassifier


class ClassicalSVM(BaseClassifier):
    """RBF-kernel SVM wrapper conforming to the BaseClassifier contract.

    Hyperparameter tuning (C, gamma) is **not** done in this class. Per the
    no-leakage protocol (decision_log §9), the tuning grid search runs
    inside the cross-validation loop where each fold's training subset is
    used to tune. This class is just a container for given hyperparameters.

    ``probability=True`` enables Platt scaling so ``predict_proba`` returns
    proper [0, 1] probabilities (slower than ``decision_function`` but
    consistent with the BaseClassifier contract). For AUC-ROC the ranking
    is identical between the two; we use ``predict_proba`` for uniformity.
    """

    def __init__(
        self,
        C: float = 1.0,
        gamma: str | float = "scale",
        seed: int = 0,
    ) -> None:
        """Configure an RBF-SVM.

        Args:
            C: Regularisation strength (passed to sklearn's SVC).
            gamma: Kernel bandwidth ("scale", "auto", or a positive float).
            seed: RNG seed (used by Platt-scaling internal CV).

        Raises:
            ValueError: On non-positive C or negative seed.
        """
        if C <= 0:
            raise ValueError(f"C must be > 0, got {C}")
        if isinstance(gamma, (int, float)) and gamma <= 0:
            raise ValueError(f"gamma must be > 0 if numeric, got {gamma}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")

        self.C = C
        self.gamma = gamma
        self.seed = seed

        self._svc: SVC | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicalSVM":
        self._svc = SVC(
            C=self.C,
            gamma=self.gamma,
            kernel="rbf",
            probability=True,
            random_state=self.seed,
        )
        self._svc.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._svc is None:
            raise NotFittedError(
                "ClassicalSVM has not been fitted; call fit(X, y) first."
            )
        return self._svc.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._svc is None:
            raise NotFittedError(
                "ClassicalSVM has not been fitted; call fit(X, y) first."
            )
        return self._svc.predict(X).astype(int)

    @property
    def is_fitted(self) -> bool:
        return self._svc is not None
