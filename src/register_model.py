"""Model registry (PRD §16).

Searches MLflow runs in the configured experiment, finds the best run by
ROC-AUC, and registers that run's model under ``churn_prediction_model`` with
descriptive tags.
"""

from __future__ import annotations

from typing import Any

from src.utils import configure_mlflow, get_logger, load_config

logger = get_logger(__name__)


def register_best_model(
    config: dict[str, Any] | None = None,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Find the best run by the selection metric and register its model.

    Returns a dict with the registered model name, version, run id, and metric.
    """
    config = config or load_config(config_path)
    experiment_name = config["model"]["experiment_name"]
    model_name = config["model"]["registered_model_name"]
    selection_metric = config["model"]["metric_for_selection"]

    mlflow = configure_mlflow()
    client = mlflow.tracking.MlflowClient()

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(
            f"Experiment '{experiment_name}' not found. Run training first."
        )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"metrics.{selection_metric} > 0",
        order_by=[f"metrics.{selection_metric} DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(
            f"No runs with metric '{selection_metric}' found in experiment "
            f"'{experiment_name}'."
        )

    best_run = runs[0]
    best_metric = best_run.data.metrics.get(selection_metric)
    model_uri = f"runs:/{best_run.info.run_id}/model"
    logger.info(
        "Best run %s (%s=%.4f) -> registering as '%s'",
        best_run.info.run_id,
        selection_metric,
        best_metric,
        model_name,
    )

    model_version = mlflow.register_model(model_uri=model_uri, name=model_name)

    # Add descriptive tags (PRD §16). Best-effort; tolerate older MLflow APIs.
    tags = {
        "stage": "candidate",
        "problem_type": "binary_classification",
        "dataset": "telco_customer_churn",
        "selection_metric": selection_metric,
        f"{selection_metric}": f"{best_metric:.4f}",
        "source_run_id": best_run.info.run_id,
    }
    for key, value in tags.items():
        try:
            client.set_model_version_tag(model_name, model_version.version, key, str(value))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not set tag %s: %s", key, exc)

    try:
        client.update_model_version(
            name=model_name,
            version=model_version.version,
            description=(
                f"Churn prediction model (best {selection_metric}={best_metric:.4f}) "
                f"from run {best_run.info.run_id}."
            ),
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not set model version description: %s", exc)

    result = {
        "registered_model_name": model_name,
        "version": model_version.version,
        "run_id": best_run.info.run_id,
        selection_metric: best_metric,
    }
    logger.info("Registered %s version %s", model_name, model_version.version)
    return result


def run_register(config_path: str | None = None) -> dict[str, Any]:
    """Airflow entrypoint."""
    return register_best_model(config_path=config_path)


if __name__ == "__main__":
    run_register()
