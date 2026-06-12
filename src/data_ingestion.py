"""Load raw / inference customer data into a pandas DataFrame."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def load_data(path: str | None = None, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load a CSV into a DataFrame.

    If ``path`` is omitted, the configured raw data path is used. The path is
    resolved against the project root so it works from any working directory.
    """
    config = config or load_config()
    csv_path = resolve_path(path or config["data"]["raw_path"])
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {csv_path}. "
            "Generate sample data with `python -m src.generate_sample_data` "
            "or place the Telco CSV there."
        )
    df = pd.read_csv(csv_path)
    logger.info("Loaded %d rows x %d cols from %s", df.shape[0], df.shape[1], csv_path)
    return df


def load_inference_data(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load the inference input CSV defined in config."""
    config = config or load_config()
    return load_data(config["data"]["inference_input_path"], config=config)
