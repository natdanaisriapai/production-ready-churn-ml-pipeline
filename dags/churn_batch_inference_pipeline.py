"""Airflow DAG: churn_batch_inference_pipeline (PRD §19, DAG 2).

validate_inference_data >> run_batch_prediction >> generate_monitoring_report

Manually triggerable (schedule=None). Loads the latest registered model from
MLflow, scores new customers, and emits a monitoring report.
"""

from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.batch_predict import run_batch_prediction
from src.data_validation import run_inference_validation
from src.monitor import run_monitoring

default_args = {
    "owner": "mlops",
    "retries": 0,
}

with DAG(
    dag_id="churn_batch_inference_pipeline",
    description="Validate inference data -> batch predict -> monitoring report.",
    default_args=default_args,
    schedule=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["churn", "inference", "mlops"],
) as dag:
    validate_inference_data = PythonOperator(
        task_id="validate_inference_data",
        python_callable=run_inference_validation,
    )

    run_batch_prediction_task = PythonOperator(
        task_id="run_batch_prediction",
        python_callable=run_batch_prediction,
    )

    generate_monitoring_report = PythonOperator(
        task_id="generate_monitoring_report",
        python_callable=run_monitoring,
    )

    validate_inference_data >> run_batch_prediction_task >> generate_monitoring_report
