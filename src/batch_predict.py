"""Batch inference (PRD §17).

Loads the latest registered model from MLflow, scores the inference dataset,
and writes a predictions CSV with the required columns:
``customerID, churn_prediction, churn_probability, prediction_timestamp``.

The registered model is a full sklearn Pipeline (preprocessor + estimator), so
the same preprocessing applied during training is applied automatically here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.data_ingestion import load_inference_data
from src.preprocessing import ID_COLUMN, clean_dataframe
from src.utils import configure_mlflow, get_logger, load_config, resolve_path

logger = get_logger(__name__)


def _load_registered_model(mlflow, model_name: str):
    """Load the latest version of the registered model.

    Tries the explicit latest version number first (works across MLflow
    versions), then falls back to the ``models:/<name>/latest`` URI.
    """
    client = mlflow.tracking.MlflowClient()
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        if versions:
            latest = max(versions, key=lambda v: int(v.version))
            uri = f"models:/{model_name}/{latest.version}"
            logger.info("Loading registered model %s version %s", model_name, latest.version)
            return mlflow.sklearn.load_model(uri)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Version lookup failed (%s); falling back to /latest", exc)
    return mlflow.sklearn.load_model(f"models:/{model_name}/latest")


def batch_predict(
    config: dict[str, Any] | None = None,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Score the inference dataset and write predictions CSV."""
    config = config or load_config(config_path)
    target_col = config["target"]["column"]
    model_name = config["model"]["registered_model_name"]

    raw = load_inference_data(config=config)
    customer_ids = (
        raw[ID_COLUMN]
        if ID_COLUMN in raw.columns
        else pd.Series(range(len(raw)), name=ID_COLUMN)
    )

    # Clean exactly as in training (drops customerID, coerces TotalCharges).
    features = clean_dataframe(raw, target_col, config)
    if target_col in features.columns:
        features = features.drop(columns=[target_col])

    mlflow = configure_mlflow()
    model = _load_registered_model(mlflow, model_name)

    proba = model.predict_proba(features)[:, 1]
    preds = (proba >= 0.5).astype(int)
    timestamp = datetime.now(timezone.utc).isoformat()

    output = pd.DataFrame(
        {
            "customerID": customer_ids.to_numpy(),
            "churn_prediction": preds,
            "churn_probability": proba.round(6),
            "prediction_timestamp": timestamp,
        }
    )

    out_path = resolve_path(config["data"]["prediction_output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(out_path, index=False)
    logger.info(
        "Wrote %d predictions -> %s (predicted churn rate=%.1f%%)",
        len(output),
        out_path,
        100 * preds.mean(),
    )

    return {
        "prediction_output_path": str(out_path),
        "n_rows": int(len(output)),
        "predicted_churn_rate": float(preds.mean()),
        "average_churn_probability": float(proba.mean()),
    }


def run_batch_prediction(config_path: str | None = None) -> dict[str, Any]:
    """Airflow entrypoint."""
    return batch_predict(config_path=config_path)


if __name__ == "__main__":
    run_batch_prediction()
