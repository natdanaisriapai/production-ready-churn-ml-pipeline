"""Shared utilities: config loading, path resolution, logging, IO helpers.

Every module in the pipeline imports from here so that path handling, config
access, and MLflow setup are consistent whether the code runs from the CLI or
from inside an Airflow task container.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Project root = the directory that contains `configs/`, `src/`, `dags/`, ...
# utils.py lives at <root>/src/utils.py, so root is two parents up.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def get_project_root() -> Path:
    """Return the absolute project root directory."""
    return PROJECT_ROOT


def resolve_path(relative_or_absolute: str | os.PathLike) -> Path:
    """Resolve a config path against the project root.

    Absolute paths are returned unchanged; relative paths (as written in
    ``config.yaml``) are anchored to the project root so they work from any
    working directory and inside containers where the project is mounted.
    """
    p = Path(relative_or_absolute)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(config_path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load the YAML config. Falls back to ``configs/config.yaml``.

    The path may also be overridden with the ``CHURN_CONFIG_PATH`` env var.
    """
    if config_path is None:
        config_path = os.environ.get("CHURN_CONFIG_PATH", DEFAULT_CONFIG_PATH)
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = resolve_path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    """Return a configured module logger (idempotent)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
def get_mlflow_tracking_uri() -> str:
    """MLflow tracking URI from the environment.

    Defaults to a local SQLite store under the project root so the pipeline
    runs without a tracking server (e.g. local dev / unit tests / CLI).
    Inside Docker this is set to ``http://mlflow:5000``.
    """
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    db_path = resolve_path("mlflow/mlflow.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path}"


def configure_mlflow(experiment_name: str | None = None):
    """Set the tracking URI (and optionally the experiment). Returns the module."""
    import mlflow

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    if experiment_name:
        mlflow.set_experiment(experiment_name)
    return mlflow


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def write_json(data: Any, path: str | os.PathLike) -> Path:
    """Write ``data`` as pretty JSON, creating parent dirs. Returns the path."""
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return out


def ensure_dir(path: str | os.PathLike) -> Path:
    """Ensure a directory exists; return its resolved path."""
    d = resolve_path(path)
    d.mkdir(parents=True, exist_ok=True)
    return d
