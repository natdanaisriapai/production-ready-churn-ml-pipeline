"""Preprocessing (PRD §13).

Cleans raw Telco data, builds an sklearn ``ColumnTransformer`` (numeric: median
impute + scale; categorical: most-frequent impute + one-hot), persists the fitted
transformer with joblib, and saves processed train/test CSVs.

The fitted transformer is reused unchanged at inference time so training and
scoring apply identical transforms.
"""

from __future__ import annotations

from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_ingestion import load_data
from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

ID_COLUMN = "customerID"


def clean_dataframe(
    df: pd.DataFrame, target_col: str, config: dict[str, Any]
) -> pd.DataFrame:
    """Apply row-level cleaning shared by training and inference.

    * Coerce ``TotalCharges`` to numeric (blanks -> NaN).
    * Map the target ``Churn`` Yes/No -> 1/0 (only if present).
    * Drop ``customerID``.
    """
    df = df.copy()

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip().replace("", pd.NA),
            errors="coerce",
        )

    if target_col in df.columns:
        positive = config["target"]["positive_label"]
        df[target_col] = (df[target_col] == positive).astype(int)

    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])

    return df


def build_preprocessor(feature_df: pd.DataFrame) -> ColumnTransformer:
    """Build (unfitted) ColumnTransformer from feature dtypes."""
    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    logger.info(
        "Preprocessor built: %d numeric, %d categorical columns",
        len(numeric_cols),
        len(categorical_cols),
    )
    return preprocessor


def preprocess(
    config: dict[str, Any] | None = None,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Run the full preprocessing step for training.

    Loads raw data, cleans it, splits train/test, fits the preprocessor on the
    training features, persists it, and writes processed CSVs.

    Returns a dict with paths and shapes.
    """
    config = config or load_config(config_path)
    target_col = config["target"]["column"]
    test_size = config["training"]["test_size"]
    random_state = config["project"]["random_state"]

    raw = load_data(config=config)
    cleaned = clean_dataframe(raw, target_col, config)

    if target_col not in cleaned.columns:
        raise ValueError(f"Target column '{target_col}' not found after cleaning.")

    X = cleaned.drop(columns=[target_col])
    y = cleaned[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    preprocessor.fit(X_train)

    # Persist the fitted preprocessor for reuse in training & inference.
    preproc_path = resolve_path(config["artifacts"]["preprocessor_path"])
    preproc_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, preproc_path)
    logger.info("Saved fitted preprocessor -> %s", preproc_path)

    # Save processed (cleaned, pre-transform) train/test with target for traceability.
    train_out = resolve_path(config["data"]["processed_train_path"])
    test_out = resolve_path(config["data"]["processed_test_path"])
    train_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{target_col: y_train}).to_csv(train_out, index=False)
    X_test.assign(**{target_col: y_test}).to_csv(test_out, index=False)
    logger.info("Saved processed train -> %s, test -> %s", train_out, test_out)

    return {
        "preprocessor_path": str(preproc_path),
        "train_path": str(train_out),
        "test_path": str(test_out),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features_raw": int(X.shape[1]),
    }


def load_processed(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load processed train/test CSVs back into (X_train, y_train, X_test, y_test)."""
    target_col = config["target"]["column"]
    train = pd.read_csv(resolve_path(config["data"]["processed_train_path"]))
    test = pd.read_csv(resolve_path(config["data"]["processed_test_path"]))
    return (
        train.drop(columns=[target_col]),
        train[target_col],
        test.drop(columns=[target_col]),
        test[target_col],
    )


def run_preprocessing(config_path: str | None = None) -> dict[str, Any]:
    """Airflow entrypoint."""
    return preprocess(config_path=config_path)


if __name__ == "__main__":
    run_preprocessing()
