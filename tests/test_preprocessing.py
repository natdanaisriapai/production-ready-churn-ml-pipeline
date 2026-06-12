"""Tests for src/preprocessing.py (PRD §23)."""

from __future__ import annotations

from src.preprocessing import ID_COLUMN, build_preprocessor, clean_dataframe


def test_target_mapping(sample_df, config):
    """Churn Yes/No is mapped to 1/0 and customerID is dropped."""
    target_col = config["target"]["column"]
    cleaned = clean_dataframe(sample_df, target_col, config)

    assert set(cleaned[target_col].unique()).issubset({0, 1})
    # Original 'Yes' rows become 1.
    expected_positives = int((sample_df[config["target"]["column"]] == "Yes").sum())
    assert int(cleaned[target_col].sum()) == expected_positives
    assert ID_COLUMN not in cleaned.columns


def test_total_charges_coerced_to_numeric(sample_df, config):
    """The blank TotalCharges value becomes NaN and the column is numeric."""
    cleaned = clean_dataframe(sample_df, config["target"]["column"], config)
    assert cleaned["TotalCharges"].dtype.kind == "f"  # float
    assert cleaned["TotalCharges"].isna().sum() >= 1


def test_preprocessor_output_shape(sample_df, config):
    """Fitted preprocessor transforms to a 2D array with one row per input."""
    target_col = config["target"]["column"]
    cleaned = clean_dataframe(sample_df, target_col, config)
    X = cleaned.drop(columns=[target_col])

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    arr = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert arr.shape[0] == len(X)
    assert arr.shape[1] > X.shape[1]  # one-hot expands categorical columns
