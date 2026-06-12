"""Data validation for raw training data and inference data (PRD §12).

Runs a set of structural / quality checks and writes a JSON report. If any
*hard* check fails the function raises ``DataValidationError`` so that an
Airflow task is marked failed.

The same engine validates both training data (target column required) and
inference data (target column not expected) via the ``require_target`` flag.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_ingestion import load_data
from src.utils import get_logger, load_config, write_json

logger = get_logger(__name__)

# Columns the Telco schema must contain (excluding the target).
REQUIRED_FEATURE_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


class DataValidationError(Exception):
    """Raised when a hard validation check fails."""


def _missing_value_ratios(df: pd.DataFrame) -> dict[str, float]:
    """Per-column missing ratio, treating blank/whitespace strings as missing."""
    cleaned = df.replace(r"^\s*$", pd.NA, regex=True)
    return {col: round(float(cleaned[col].isna().mean()), 4) for col in df.columns}


def _total_charges_convertible(df: pd.DataFrame) -> tuple[bool, int]:
    """Check TotalCharges coerces to numeric (blanks allowed -> NaN).

    Returns (ok, n_non_blank_unconvertible). ``ok`` is False only when a
    *non-blank* value fails to parse, since blanks are an expected quirk.
    """
    if "TotalCharges" not in df.columns:
        return True, 0
    raw = df["TotalCharges"].astype(str).str.strip()
    non_blank = raw[raw != ""]
    coerced = pd.to_numeric(non_blank, errors="coerce")
    bad = int(coerced.isna().sum())
    return bad == 0, bad


def validate(
    df: pd.DataFrame | None = None,
    *,
    require_target: bool = True,
    config: dict[str, Any] | None = None,
    report_path: str | None = None,
    data_path: str | None = None,
) -> dict[str, Any]:
    """Validate a DataFrame and write a JSON report.

    Args:
        df: data to validate. If None, loads from ``data_path`` or the config
            raw path.
        require_target: whether the ``Churn`` target column must be present and
            contain only valid labels (True for training, False for inference).
        report_path: where to write the JSON report (defaults per config).
        data_path: optional CSV path to load when ``df`` is None.

    Returns the report dict. Raises ``DataValidationError`` on hard failures.
    """
    config = config or load_config()
    target_col = config["target"]["column"]
    valid_labels = {config["target"]["positive_label"], config["target"]["negative_label"]}
    missing_threshold = config["monitoring"]["missing_value_threshold"]

    if df is None:
        df = load_data(data_path, config=config)

    checks: dict[str, Any] = {}
    errors: list[str] = []
    warnings: list[str] = []

    # 1 & 8. File loaded with at least one row.
    checks["has_rows"] = len(df) > 0
    if not checks["has_rows"]:
        errors.append("Dataset has no rows.")

    # 2. Required feature columns exist.
    missing_cols = [c for c in REQUIRED_FEATURE_COLUMNS if c not in df.columns]
    checks["required_columns_present"] = not missing_cols
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    # 3. Target column exists (training only).
    if require_target:
        checks["target_column_present"] = target_col in df.columns
        if target_col not in df.columns:
            errors.append(f"Target column '{target_col}' is missing.")

    # 4. No duplicated customer IDs.
    if "customerID" in df.columns:
        n_dupes = int(df["customerID"].duplicated().sum())
        checks["no_duplicate_customer_ids"] = n_dupes == 0
        if n_dupes:
            errors.append(f"Found {n_dupes} duplicated customerID values.")

    # 5. Missing value ratio per column (warn over threshold).
    ratios = _missing_value_ratios(df)
    checks["missing_value_ratio"] = ratios
    over = {c: r for c, r in ratios.items() if r > missing_threshold}
    if over:
        warnings.append(
            f"Columns exceeding missing-value threshold ({missing_threshold}): {over}"
        )

    # 6. Target has only valid labels (training only).
    if require_target and target_col in df.columns:
        observed = set(df[target_col].dropna().unique())
        invalid = observed - valid_labels
        checks["target_labels_valid"] = not invalid
        if invalid:
            errors.append(
                f"Target '{target_col}' has invalid labels {invalid}; "
                f"expected subset of {valid_labels}."
            )

    # 7. TotalCharges convertible to numeric.
    tc_ok, tc_bad = _total_charges_convertible(df)
    checks["total_charges_numeric"] = tc_ok
    if not tc_ok:
        errors.append(f"TotalCharges has {tc_bad} non-blank values that are not numeric.")

    passed = len(errors) == 0
    report = {
        "passed": passed,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "require_target": require_target,
        "checks": checks,
        "warnings": warnings,
        "errors": errors,
    }

    if report_path is None:
        key = (
            "data_validation_report_path"
            if require_target
            else "inference_validation_report_path"
        )
        report_path = config["artifacts"][key]
    out = write_json(report, report_path)
    logger.info("Validation %s. Report -> %s", "PASSED" if passed else "FAILED", out)
    for w in warnings:
        logger.warning(w)

    if not passed:
        raise DataValidationError("; ".join(errors))
    return report


def run_validation(config_path: str | None = None) -> dict[str, Any]:
    """Airflow entrypoint: validate the raw training dataset."""
    config = load_config(config_path)
    return validate(require_target=True, config=config)


def run_inference_validation(config_path: str | None = None) -> dict[str, Any]:
    """Airflow entrypoint: validate the inference dataset (no target required)."""
    config = load_config(config_path)
    return validate(
        require_target=False,
        config=config,
        data_path=config["data"]["inference_input_path"],
    )


if __name__ == "__main__":
    run_validation()
