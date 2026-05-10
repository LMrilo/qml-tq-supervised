"""Classification metrics for the QML evaluation protocol.

All metrics are computed via scikit-learn to ensure consistency with
the broader ML literature. The single entry-point ``compute_metrics``
bundles all four Level-1 metrics into one dict so the CV loop makes
exactly one call per fold.
"""

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """Compute all Level-1 classification metrics for one fold.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``, values in {0, 1}.
            Label 1 = malignant (positive class).
        y_pred: Predicted binary labels, shape ``(n_samples,)``, values in {0, 1}.
            Typically obtained via ``model.predict(X)`` (threshold 0.5).
        y_proba: Predicted probability of the positive class (malignant), shape
            ``(n_samples,)``. This is column 1 of ``model.predict_proba(X)``, i.e.
            ``predict_proba(X)[:, 1]``. Do **not** pass the full (n_samples, 2) matrix.

    Returns:
        Dictionary with keys:
            - ``"auc_roc"``: Area under the ROC curve (primary model-selection metric).
              Returns ``float('nan')`` if ``y_true`` contains only one class.
            - ``"recall"``: Sensitivity / recall on the malignant class (y=1).
            - ``"mcc"``: Matthews Correlation Coefficient ∈ [−1, +1].
            - ``"accuracy"``: Fraction of correctly classified samples.
    """
    # AUC-ROC requires both classes to be present; gracefully handle degenerate folds.
    if len(np.unique(y_true)) < 2:
        warnings.warn(
            "y_true contains only one class; AUC-ROC is undefined and will be NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y_true, y_proba))

    return {
        "auc_roc": auc,
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
