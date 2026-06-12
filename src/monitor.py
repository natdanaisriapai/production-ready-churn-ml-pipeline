"""Monitoring report (PRD §18).

Reads the batch predictions CSV and emits a simple JSON report: row count,
per-column missing rate, average churn probability, predicted churn rate, a
timestamp, and threshold-based warnings. Intended as a lightweight stand-in for
a full drift-monitoring tool (Evidently is a Future Improvement).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.utils import get_logger, load_config, resolve_path, write_json

logger = get_logger(__name__)


def generate_report(
    config: dict[str, Any] | None = None,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Build the monitoring report from the predictions CSV and write it to JSON."""
    config = config or load_config(config_path)
    missing_threshold = config["monitoring"]["missing_value_threshold"]

    pred_path = resolve_path(config["data"]["prediction_output_path"])
    if not pred_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {pred_path}. Run batch inference first."
        )
    df = pd.read_csv(pred_path)

    missing_rate = {
        col: round(float(df[col].isna().mean()), 4) for col in df.columns
    }
    avg_prob = float(df["churn_probability"].mean()) if "churn_probability" in df else 0.0
    churn_rate = (
        float(df["churn_prediction"].mean()) if "churn_prediction" in df else 0.0
    )

    warnings: list[str] = []
    over_missing = {c: r for c, r in missing_rate.items() if r > missing_threshold}
    if over_missing:
        warnings.append(
            f"Missing value rate exceeds threshold ({missing_threshold}): {over_missing}"
        )
    # Flag a genuinely degenerate average churn probability: a healthy model on
    # Telco data averages roughly the base churn rate (~0.15-0.3), so we only warn
    # when the model is predicting almost everything one way (near 0 or near 1),
    # which signals a broken model or badly drifted input. We use fixed extreme
    # bounds here; ``drift_threshold`` is reserved for future feature-drift checks.
    low_bound = 0.05
    high_bound = 0.95
    if avg_prob < low_bound:
        warnings.append(
            f"Average churn probability {avg_prob:.2f} is unusually low "
            f"(< {low_bound:.2f}); model may be degenerate or input drifted."
        )
    elif avg_prob > high_bound:
        warnings.append(
            f"Average churn probability {avg_prob:.2f} is unusually high "
            f"(> {high_bound:.2f}); model may be degenerate or input drifted."
        )

    report = {
        "num_rows": int(len(df)),
        "average_churn_probability": round(avg_prob, 4),
        "predicted_churn_rate": round(churn_rate, 4),
        "missing_value_rate": missing_rate,
        "warnings": warnings,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    out = write_json(report, config["monitoring"]["report_path"])
    logger.info("Monitoring report -> %s (%d warnings)", out, len(warnings))
    for w in warnings:
        logger.warning(w)
    return report


def run_monitoring(config_path: str | None = None) -> dict[str, Any]:
    """Airflow entrypoint."""
    return generate_report(config_path=config_path)


if __name__ == "__main__":
    run_monitoring()
