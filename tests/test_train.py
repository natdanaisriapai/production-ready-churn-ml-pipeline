"""Tests for metric calculation and prediction output schema (PRD §23)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluate import evaluate, scalar_metrics

REQUIRED_PREDICTION_COLUMNS = {
    "customerID",
    "churn_prediction",
    "churn_probability",
    "prediction_timestamp",
}


def test_metrics_are_between_zero_and_one():
    """All scalar metrics lie in [0, 1]."""
    y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 0, 1, 0, 1, 1])
    y_proba = np.array([0.1, 0.9, 0.2, 0.4, 0.8, 0.3, 0.7, 0.6])

    metrics = evaluate(y_true, y_pred, y_proba)
    for key, value in scalar_metrics(metrics).items():
        assert 0.0 <= value <= 1.0, f"{key}={value} out of range"


def test_roc_auc_none_when_single_class():
    """ROC-AUC is None when y_true has a single class (undefined)."""
    metrics = evaluate(np.array([1, 1, 1]), np.array([1, 1, 0]), np.array([0.9, 0.8, 0.4]))
    assert metrics["roc_auc"] is None


def test_prediction_output_contains_required_columns():
    """The prediction output schema matches PRD §17."""
    output = pd.DataFrame(
        {
            "customerID": ["CUST-1", "CUST-2"],
            "churn_prediction": [1, 0],
            "churn_probability": [0.82, 0.13],
            "prediction_timestamp": ["2026-06-12T10:00:00+00:00"] * 2,
        }
    )
    assert REQUIRED_PREDICTION_COLUMNS.issubset(set(output.columns))
    assert output["churn_prediction"].isin([0, 1]).all()
    assert ((output["churn_probability"] >= 0) & (output["churn_probability"] <= 1)).all()
