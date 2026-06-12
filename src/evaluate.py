"""Evaluation metrics (PRD §15).

Pure functions that compute a metrics dict from predictions. Imported by
``train.py``; kept dependency-light so it is trivially unit-testable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute the standard classification metrics.

    Args:
        y_true: ground-truth binary labels.
        y_pred: predicted binary labels.
        y_proba: predicted probabilities for the positive class (for ROC-AUC).
            If None, ``roc_auc`` is set to None.

    Returns a dict containing accuracy, precision, recall, f1, roc_auc,
    confusion_matrix (list of lists) and classification_report (dict).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }

    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, np.asarray(y_proba)))
    else:
        metrics["roc_auc"] = None

    return metrics


def scalar_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Extract just the scalar metrics suitable for MLflow ``log_metrics``."""
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    return {k: metrics[k] for k in keys if metrics.get(k) is not None}
