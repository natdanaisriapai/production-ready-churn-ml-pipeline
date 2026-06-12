"""Generate a synthetic, schema-correct Telco Customer Churn dataset.

This lets the whole pipeline run out of the box with zero Kaggle setup. The
generated CSV mirrors the real Telco dataset's columns and quirks:

* ``customerID`` string IDs
* ``TotalCharges`` stored as a *string* with a handful of blank values
  (exactly the gotcha the real dataset has, which preprocessing must handle)
* ``Churn`` as ``Yes`` / ``No``

The churn label is generated from a simple logistic function of a few drivers
(short tenure, month-to-month contract, high monthly charges, electronic-check
payment) so trained models actually learn signal rather than noise.

To use the *real* dataset instead, download it from Kaggle and place it at
``data/raw/Telco-Customer-Churn.csv`` (see the README).

Usage:
    python -m src.generate_sample_data            # default sizes
    python -m src.generate_sample_data --rows 2000 --inference-rows 100
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

# Categorical option sets matching the real Telco schema.
_GENDER = ["Female", "Male"]
_YES_NO = ["Yes", "No"]
_INTERNET = ["DSL", "Fiber optic", "No"]
_NO_INTERNET = "No internet service"
_NO_PHONE = "No phone service"
_CONTRACT = ["Month-to-month", "One year", "Two year"]
_PAYMENT = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _internet_dependent(rng: np.random.Generator, has_internet: bool) -> str:
    """Service columns that read 'No internet service' when there's no internet."""
    if not has_internet:
        return _NO_INTERNET
    return rng.choice(_YES_NO)


def _build_rows(n: int, rng: np.random.Generator, *, with_churn: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n):
        tenure = int(rng.integers(0, 73))  # 0..72 months
        contract = rng.choice(_CONTRACT, p=[0.55, 0.21, 0.24])
        payment = rng.choice(_PAYMENT)
        monthly = round(float(rng.uniform(18.0, 120.0)), 2)

        internet_kind = rng.choice(_INTERNET, p=[0.34, 0.44, 0.22])
        has_internet = internet_kind != "No"

        has_phone = rng.random() > 0.10
        multiple_lines = (
            _NO_PHONE if not has_phone else rng.choice(_YES_NO)
        )

        # TotalCharges roughly tracks tenure * monthly, with noise.
        total = round(monthly * tenure + float(rng.normal(0, 25)), 2)
        total = max(total, monthly)  # never below one month

        prefix = "INF" if not with_churn else "CUST"
        row: dict[str, Any] = {
            "customerID": f"{prefix}-{i:05d}-{rng.integers(1000, 9999)}",
            "gender": rng.choice(_GENDER),
            "SeniorCitizen": int(rng.random() < 0.16),
            "Partner": rng.choice(_YES_NO),
            "Dependents": rng.choice(_YES_NO, p=[0.30, 0.70]),
            "tenure": tenure,
            "PhoneService": "Yes" if has_phone else "No",
            "MultipleLines": multiple_lines,
            "InternetService": internet_kind,
            "OnlineSecurity": _internet_dependent(rng, has_internet),
            "OnlineBackup": _internet_dependent(rng, has_internet),
            "DeviceProtection": _internet_dependent(rng, has_internet),
            "TechSupport": _internet_dependent(rng, has_internet),
            "StreamingTV": _internet_dependent(rng, has_internet),
            "StreamingMovies": _internet_dependent(rng, has_internet),
            "Contract": contract,
            "PaperlessBilling": rng.choice(_YES_NO),
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            # Stored as string to mirror the real dataset; a few become blank below.
            "TotalCharges": f"{total}",
        }

        if with_churn:
            # Logistic churn driver: short tenure, M2M contract, high charges,
            # electronic check payment all push churn probability up.
            logit = (
                -1.2
                - 0.045 * tenure
                + (1.4 if contract == "Month-to-month" else -0.6)
                + 0.015 * (monthly - 65.0)
                + (0.8 if payment == "Electronic check" else -0.2)
                + (0.3 if row["SeniorCitizen"] == 1 else 0.0)
            )
            churn_prob = _sigmoid(logit)
            row["Churn"] = "Yes" if rng.random() < churn_prob else "No"

        rows.append(row)
    return rows


def _inject_blank_total_charges(df: pd.DataFrame, rng: np.random.Generator, frac: float = 0.005) -> None:
    """Blank out a few TotalCharges values (real dataset has ~11 such rows)."""
    n_blank = max(1, int(len(df) * frac))
    idx = rng.choice(df.index, size=min(n_blank, len(df)), replace=False)
    df.loc[idx, "TotalCharges"] = " "


def generate(
    rows: int = 1500,
    inference_rows: int = 80,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> tuple[str, str]:
    """Generate training (with Churn) and inference (no Churn) CSVs.

    Returns the (raw_path, inference_path) written.
    """
    config = config or load_config()
    seed = config["project"]["random_state"] if seed is None else seed
    rng = np.random.default_rng(seed)

    raw_path = resolve_path(config["data"]["raw_path"])
    inf_path = resolve_path(config["data"]["inference_input_path"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    inf_path.parent.mkdir(parents=True, exist_ok=True)

    train_df = pd.DataFrame(_build_rows(rows, rng, with_churn=True))
    _inject_blank_total_charges(train_df, rng)
    train_df.to_csv(raw_path, index=False)
    logger.info(
        "Wrote %d training rows to %s (churn rate=%.1f%%)",
        len(train_df),
        raw_path,
        100 * (train_df["Churn"] == "Yes").mean(),
    )

    inf_df = pd.DataFrame(_build_rows(inference_rows, rng, with_churn=False))
    _inject_blank_total_charges(inf_df, rng)
    inf_df.to_csv(inf_path, index=False)
    logger.info("Wrote %d inference rows to %s", len(inf_df), inf_path)

    return str(raw_path), str(inf_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic Telco churn data.")
    parser.add_argument("--rows", type=int, default=1500, help="Training rows to generate.")
    parser.add_argument(
        "--inference-rows", type=int, default=80, help="Inference rows to generate."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(rows=args.rows, inference_rows=args.inference_rows)
