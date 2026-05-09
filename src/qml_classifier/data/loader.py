"""Data loading and train/test splitting for the Breast Cancer Wisconsin dataset.

The dataset is hardcoded — this is a deliberate design choice documented in
decision_log.md section 10. Abstracting the dataset source would be
over-engineering for a task with a single fixed dataset.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer as _sklearn_load
from sklearn.model_selection import train_test_split


def load_breast_cancer_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the Breast Cancer Wisconsin (Diagnostic) dataset.

    Returns:
        X: Feature matrix of shape (569, 30), dtype float64.
        y: Binary label vector of shape (569,), dtype int64.
            1 = malignant, 0 = benign.

    Note:
        sklearn encodes 0 = malignant, 1 = benign. This function remaps to
        1 = malignant, 0 = benign so that the positive class is the clinically
        costly one and standard sklearn metrics (pos_label=1) measure
        sensitivity on malignant samples, consistent with the recall objective
        in decision_log.md section 8.
    """
    raw = _sklearn_load()
    X = raw.data.astype(np.float64)
    y = (1 - raw.target).astype(np.int64)  # remap: sklearn 0=malignant → y=1
    return X, y


def make_holdout_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a stratified train/test split.

    Stratification preserves class proportions in both splits, which is
    required given the 37/63 malignant/benign imbalance.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        y: Label vector of shape (n_samples,).
        test_size: Fraction of samples reserved for the test set. Default 0.2,
            yielding ~114 test samples on the full dataset.
        seed: Random seed for reproducible splits.

    Returns:
        X_train, X_test, y_train, y_test as numpy arrays.

    Raises:
        ValueError: If ``test_size`` is not strictly in (0, 1), or if
            ``seed`` is negative.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size!r}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed!r}")
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
