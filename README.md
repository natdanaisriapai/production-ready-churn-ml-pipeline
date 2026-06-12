# Customer Churn MLOps Pipeline with Airflow and MLflow

An end-to-end, reproducible MLOps pipeline for **customer churn prediction** on the
Telco Customer Churn dataset. It demonstrates not just model training but a
*maintainable* ML workflow: data validation, preprocessing, experiment tracking,
model registry, batch inference, and monitoring — all orchestrated with **Apache
Airflow** and tracked with **MLflow**, runnable locally with **Docker Compose**.

> This project demonstrates an end-to-end maintainable machine learning pipeline
> for customer churn prediction. It uses Apache Airflow for workflow orchestration
> and MLflow for experiment tracking and model registry. The pipeline includes data
> validation, preprocessing, model training, model evaluation, batch inference, and
> basic monitoring for ML pipeline maintenance.

---

## Overview

| Component | Tool |
|-----------|------|
| Orchestration | Apache Airflow 2.10 (LocalExecutor + Postgres) |
| Experiment tracking & registry | MLflow 2.16 (SQLite backend, artifact serving) |
| Modelling | scikit-learn (Logistic Regression, Random Forest, Gradient Boosting) |
| Reproducible environment | Docker Compose |
| Data validation & monitoring | Custom JSON-report scripts |

## Business Problem

Customer churn directly erodes recurring revenue. Predicting *which* customers are
likely to churn lets a business intervene (offers, outreach, plan changes) before
they leave. This pipeline produces a churn probability per customer for use in batch
retention workflows.

## MLOps Architecture

```text
            ┌────────────────┐
            │ Raw Churn Data │
            └───────┬────────┘
                    │
                    ▼
            ┌────────────────┐
            │ Data Validation│
            └───────┬────────┘
                    │
                    ▼
            ┌────────────────┐
            │ Preprocessing  │
            └───────┬────────┘
                    │
                    ▼
            ┌────────────────┐
            │ Model Training │
            └───────┬────────┘
                    │
                    ▼
            ┌────────────────┐
            │ MLflow Tracking│
            └───────┬────────┘
                    │
                    ▼
            ┌────────────────┐
            │ Model Registry │
            └───────┬────────┘
                    │
                    ▼
            ┌────────────────┐
            │ Batch Inference│
            └───────┬────────┘
                    │
                    ▼
            ┌────────────────┐
            │ Monitoring     │
            └────────────────┘
```

## Dataset

The **Telco Customer Churn** dataset (binary classification; target column `Churn`,
labels `Yes`/`No`). Each row is a customer with demographics, account/contract
details, services, and charges.

This repo ships a **synthetic data generator** so it runs out of the box with no
Kaggle account required:

```bash
python -m src.generate_sample_data
```

The synthetic data is schema-correct (including the real dataset's `TotalCharges`
blank-string quirk) and has a realistic churn signal driven by tenure, contract
type, monthly charges, and payment method.

To use the **real** dataset instead, download
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
from Kaggle and save it as `data/raw/Telco-Customer-Churn.csv`.

## Project Structure

```text
.
├── dags/                              # Airflow DAGs
│   ├── churn_training_pipeline.py
│   └── churn_batch_inference_pipeline.py
├── src/                               # Pipeline modules (importable + CLI)
│   ├── utils.py                       # config / paths / logging / MLflow setup
│   ├── generate_sample_data.py        # synthetic Telco data
│   ├── data_ingestion.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── register_model.py
│   ├── batch_predict.py
│   └── monitor.py
├── configs/config.yaml                # single source of truth
├── data/{raw,processed,inference,predictions}/
├── artifacts/{reports,plots,monitoring}/
├── tests/                             # pytest unit tests
├── Dockerfile                         # MLflow tracking server image
├── Dockerfile.airflow                 # Airflow image + ML libraries
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Pipeline Design

All logic lives in `src/` as plain functions with both a CLI entrypoint
(`python -m src.<module>`) and an Airflow task entrypoint (`run_*`). Paths and
hyperparameters come from `configs/config.yaml`, resolved against the project root so
the same code runs identically from the CLI and inside containers.

A single sklearn `ColumnTransformer` is fitted during preprocessing, persisted with
joblib, and embedded in the logged sklearn `Pipeline` — so training and inference
apply **identical** transforms.

## Airflow DAGs

**`churn_training_pipeline`** (manual trigger, `schedule=None`):

```text
validate_data >> preprocess_data >> train_models >> register_best_model
```

**`churn_batch_inference_pipeline`** (manual trigger, `schedule=None`):

```text
validate_inference_data >> run_batch_prediction >> generate_monitoring_report
```

## MLflow Experiment Tracking

Each model is logged to the `customer_churn_experiment` experiment with:

- **Parameters:** `model_name`, `random_state`, `test_size`, and model hyperparameters
- **Metrics:** `accuracy`, `precision`, `recall`, `f1`, `roc_auc`
- **Artifacts:** `classification_report.json`, `confusion_matrix.png`, and
  `feature_importance.png` (when the model exposes importances/coefficients)
- **Model:** the full sklearn `Pipeline` via `mlflow.sklearn.log_model` (with an input
  example so a signature is inferred)

## Model Training

Three models are trained (`src/train.py`): Logistic Regression, Random Forest, and
Gradient Boosting. The **best model is selected by ROC-AUC** and registered.

## Batch Inference

`src/batch_predict.py` loads the latest registered `churn_prediction_model`, scores
`data/inference/new_customers.csv`, and writes
`data/predictions/churn_predictions.csv` with columns:

```text
customerID, churn_prediction, churn_probability, prediction_timestamp
```

## Monitoring

`src/monitor.py` writes `artifacts/monitoring/monitoring_report.json` with row count,
per-column missing rate, average churn probability, predicted churn rate, a timestamp,
and warnings when missing-value rates exceed the threshold or the average probability
collapses to a degenerate extreme.

## How to Run Locally

### Option A — Docker Compose (full Airflow + MLflow stack)

```bash
# 1. (mandatory) copy env defaults
cp .env.example .env

# 2. generate sample data so the DAGs have something to read
python -m src.generate_sample_data      # or use a venv (see Option B)

# 3. build and start the stack
docker compose up -d --build
```

- Airflow UI → http://localhost:8080  (user: `airflow` / pass: `airflow`)
- MLflow UI → http://localhost:5001  (host 5000 is reserved by macOS AirPlay; override with `MLFLOW_HOST_PORT`)

Then in the Airflow UI, unpause and trigger **`churn_training_pipeline`**, wait for it
to finish, then trigger **`churn_batch_inference_pipeline`**. Stop everything with:

```bash
docker compose down          # add -v to also drop the Postgres volume
```

### Option B — Local Python (no Airflow, fastest for development)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.generate_sample_data        # create data
pytest tests/                             # run unit tests

# run the pipeline steps in order (uses a local sqlite MLflow store by default)
python -m src.data_validation
python -m src.preprocessing
python -m src.train
python -m src.register_model
python -m src.batch_predict
python -m src.monitor

# inspect experiments locally
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db   # http://localhost:5000
```

## Example Outputs

`data/predictions/churn_predictions.csv`:

```csv
customerID,churn_prediction,churn_probability,prediction_timestamp
INF-00000-2672,0,0.009763,2026-06-12T10:11:52+00:00
INF-00001-7927,0,0.163461,2026-06-12T10:11:52+00:00
```

`artifacts/monitoring/monitoring_report.json`:

```json
{
  "num_rows": 80,
  "average_churn_probability": 0.1752,
  "predicted_churn_rate": 0.075,
  "missing_value_rate": { "churn_probability": 0.0 },
  "warnings": [],
  "created_at": "2026-06-12T10:12:38+00:00"
}
```

## Commands

| Action | Command |
|--------|---------|
| Start services | `docker compose up -d --build` |
| Stop services | `docker compose down` |
| Run tests | `pytest tests/` |
| Generate sample data | `python -m src.generate_sample_data` |
| Run training | `python -m src.train` |
| Run batch inference | `python -m src.batch_predict` |

## Future Improvements

1. Great Expectations or Pandera for stronger data validation
2. Evidently AI for proper drift monitoring
3. Hyperparameter tuning with Optuna
4. Model promotion workflow (staging → production)
5. CI/CD with GitHub Actions
6. FastAPI model-serving endpoint
7. Drift-triggered retraining
8. PostgreSQL / MinIO as MLflow artifact backend
9. Streamlit dashboard for prediction monitoring
