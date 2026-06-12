"""Model training with MLflow tracking (PRD §14).

Trains Logistic Regression, Random Forest, and Gradient Boosting on the
preprocessed data. For each model it logs parameters, metrics, and artifacts
(classification report, confusion matrix, feature importance when available)
to an MLflow run, and logs the fitted sklearn Pipeline (preprocessor + model).

The best model by ROC-AUC is selected and returned.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend for containers / CI
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate, scalar_metrics
from src.preprocessing import load_processed, preprocess
from src.utils import (
    configure_mlflow,
    get_logger,
    load_config,
    resolve_path,
    write_json,
)

logger = get_logger(__name__)


def build_models(random_state: int) -> dict[str, Any]:
    """Map of model_name -> unfitted estimator (PRD §14)."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
    }


def _plot_confusion_matrix(cm: list[list[int]], path: Path) -> None:
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], labels=["No", "Yes"])
    ax.set_yticks([0, 1], labels=["No", "Yes"])
    ax.set_title("Confusion Matrix")
    for (i, j), v in np.ndenumerate(cm_arr):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm_arr.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_feature_importance(
    estimator: Any, feature_names: list[str], path: Path, top_n: int = 20
) -> bool:
    """Plot feature importance if the estimator exposes one. Returns True if plotted."""
    importances = None
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.ravel(estimator.coef_))
    if importances is None:
        return False

    n = min(len(feature_names), len(importances))
    order = np.argsort(importances[:n])[::-1][:top_n]
    names = [feature_names[i] for i in order]
    vals = importances[order]

    fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(order))))
    ax.barh(range(len(order)), vals[::-1])
    ax.set_yticks(range(len(order)), labels=names[::-1], fontsize=8)
    ax.set_xlabel("Importance")
    ax.set_title("Top Feature Importances")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def _feature_names(pipeline: Pipeline) -> list[str]:
    """Best-effort transformed feature names from the fitted preprocessor."""
    try:
        return list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    except Exception:  # pragma: no cover - defensive
        return []


def train(
    config: dict[str, Any] | None = None,
    config_path: str | None = None,
    run_preprocessing_if_missing: bool = True,
) -> dict[str, Any]:
    """Train all configured models, log to MLflow, return best-model summary."""
    config = config or load_config(config_path)
    random_state = config["project"]["random_state"]
    experiment_name = config["model"]["experiment_name"]
    selection_metric = config["model"]["metric_for_selection"]

    # Ensure preprocessing artifacts exist.
    preproc_path = resolve_path(config["artifacts"]["preprocessor_path"])
    train_path = resolve_path(config["data"]["processed_train_path"])
    if run_preprocessing_if_missing and not (preproc_path.exists() and train_path.exists()):
        logger.info("Processed data/preprocessor missing; running preprocessing first.")
        preprocess(config=config)

    preprocessor = joblib.load(preproc_path)
    X_train, y_train, X_test, y_test = load_processed(config)

    mlflow = configure_mlflow(experiment_name)
    selected = [m for m in config["training"]["models"] if m in build_models(random_state)]
    candidates = build_models(random_state)

    results: list[dict[str, Any]] = []

    for name in selected:
        estimator = candidates[name]
        logger.info("Training model: %s", name)
        with mlflow.start_run(run_name=name) as run:
            pipeline = Pipeline(
                steps=[("preprocessor", preprocessor), ("model", estimator)]
            )
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics = evaluate(y_test.to_numpy(), y_pred, y_proba)

            # --- params ---
            mlflow.log_params(
                {
                    "model_name": name,
                    "random_state": random_state,
                    "test_size": config["training"]["test_size"],
                }
            )
            mlflow.log_params({f"hp_{k}": v for k, v in estimator.get_params().items()})

            # --- metrics ---
            mlflow.log_metrics(scalar_metrics(metrics))

            # --- artifacts ---
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                report_file = tmp_path / "classification_report.json"
                write_json(metrics["classification_report"], report_file)
                mlflow.log_artifact(str(report_file))

                cm_file = tmp_path / "confusion_matrix.png"
                _plot_confusion_matrix(metrics["confusion_matrix"], cm_file)
                mlflow.log_artifact(str(cm_file))

                fi_file = tmp_path / "feature_importance.png"
                if _plot_feature_importance(
                    pipeline.named_steps["model"], _feature_names(pipeline), fi_file
                ):
                    mlflow.log_artifact(str(fi_file))

            # --- model --- (log an input example so MLflow infers a signature)
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                input_example=X_test.head(5),
            )

            roc = metrics.get("roc_auc")
            logger.info(
                "%s done | roc_auc=%.4f f1=%.4f acc=%.4f",
                name,
                roc if roc is not None else float("nan"),
                metrics["f1"],
                metrics["accuracy"],
            )
            results.append(
                {
                    "model_name": name,
                    "run_id": run.info.run_id,
                    "metrics": scalar_metrics(metrics),
                    selection_metric: metrics.get(selection_metric),
                }
            )

    if not results:
        raise RuntimeError("No models were trained; check config 'training.models'.")

    best = max(results, key=lambda r: (r.get(selection_metric) or -1.0))
    logger.info(
        "Best model: %s (%s=%.4f, run_id=%s)",
        best["model_name"],
        selection_metric,
        best.get(selection_metric) or -1.0,
        best["run_id"],
    )

    summary = {
        "experiment_name": experiment_name,
        "selection_metric": selection_metric,
        "results": results,
        "best_model": best,
    }
    # Persist a small summary artifact for downstream tasks / debugging.
    write_json(summary, resolve_path("artifacts/reports/training_summary.json"))
    return summary


def run_training(config_path: str | None = None) -> dict[str, Any]:
    """Airflow entrypoint."""
    return train(config_path=config_path)


if __name__ == "__main__":
    run_training()
