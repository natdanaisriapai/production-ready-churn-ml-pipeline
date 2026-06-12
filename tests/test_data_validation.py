"""Tests for src/data_validation.py (PRD §23)."""

from __future__ import annotations

import pytest

from src.data_validation import (
    REQUIRED_FEATURE_COLUMNS,
    DataValidationError,
    validate,
)


def test_required_columns_exist(sample_df, config, tmp_path):
    """A valid frame passes and all required columns are reported present."""
    report = validate(
        sample_df,
        require_target=True,
        config=config,
        report_path=str(tmp_path / "report.json"),
    )
    assert report["passed"] is True
    assert report["checks"]["required_columns_present"] is True
    assert report["checks"]["target_column_present"] is True


def test_missing_required_column_fails(sample_df, config, tmp_path):
    """Dropping a required column triggers a hard validation failure."""
    broken = sample_df.drop(columns=["Contract"])
    with pytest.raises(DataValidationError):
        validate(
            broken,
            require_target=True,
            config=config,
            report_path=str(tmp_path / "report.json"),
        )


def test_required_feature_columns_constant_is_complete():
    """Guard against accidentally shrinking the required-columns contract."""
    assert "customerID" in REQUIRED_FEATURE_COLUMNS
    assert "TotalCharges" in REQUIRED_FEATURE_COLUMNS
    assert len(REQUIRED_FEATURE_COLUMNS) == 20
