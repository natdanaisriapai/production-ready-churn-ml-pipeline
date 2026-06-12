"""Shared pytest fixtures: a tiny in-memory Telco-like frame and config."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Make the project root importable so `import src...` works under pytest.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config  # noqa: E402


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def sample_df():
    """A small, schema-correct frame with the TotalCharges-blank quirk."""
    rows = []
    contracts = ["Month-to-month", "One year", "Two year"]
    for i in range(40):
        churn = "Yes" if i % 3 == 0 else "No"
        rows.append(
            {
                "customerID": f"CUST-{i:04d}",
                "gender": "Female" if i % 2 else "Male",
                "SeniorCitizen": i % 5 == 0,
                "Partner": "Yes" if i % 2 else "No",
                "Dependents": "No" if i % 3 else "Yes",
                "tenure": i % 60,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if i % 2 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": contracts[i % 3],
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 20.0 + i,
                "TotalCharges": " " if i == 7 else f"{(20.0 + i) * (i % 60 + 1):.2f}",
                "Churn": churn,
            }
        )
    return pd.DataFrame(rows)
