"""Airflow DAG: churn_training_pipeline (PRD §19, DAG 1).

validate_data >> preprocess_data >> train_models >> register_best_model

Manually triggerable (schedule=None). Each task is a thin PythonOperator that
calls into the corresponding `src` module, so all logic stays testable outside
Airflow and is shared with the CLI commands.
"""

from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.data_validation import run_validation
from src.preprocessing import run_preprocessing
from src.register_model import run_register
from src.train import run_training

default_args = {
    "owner": "mlops",
    "retries": 0,
}

with DAG(
    dag_id="churn_training_pipeline",
    description="Validate -> preprocess -> train (MLflow) -> register best model.",
    default_args=default_args,
    schedule=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["churn", "training", "mlops"],
) as dag:
    validate_data = PythonOperator(
        task_id="validate_data",
        python_callable=run_validation,
    )

    preprocess_data = PythonOperator(
        task_id="preprocess_data",
        python_callable=run_preprocessing,
    )

    train_models = PythonOperator(
        task_id="train_models",
        python_callable=run_training,
    )

    register_best_model = PythonOperator(
        task_id="register_best_model",
        python_callable=run_register,
    )

    validate_data >> preprocess_data >> train_models >> register_best_model
