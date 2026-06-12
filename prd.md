# PRD: Customer Churn MLOps Pipeline with Airflow and MLflow

## 1. Project Overview

Build an end-to-end MLOps project for customer churn prediction using the **Telco Customer Churn** dataset from Kaggle.

The goal of this project is not only to train a machine learning model, but to demonstrate a maintainable AI/ML pipeline using:

- **Apache Airflow** for workflow orchestration
- **MLflow** for experiment tracking, model logging, and model registry
- **Scikit-learn** for baseline machine learning models
- **Docker Compose** for local reproducible development
- **Data validation and monitoring scripts** for basic ML pipeline maintenance

This repository should be suitable as a GitHub portfolio project for an AI Engineer / Machine Learning Engineer / MLOps beginner-to-intermediate role.

---

## 2. Repository Name

Recommended repository name:

```text
airflow-mlflow-churn-prediction
```

Alternative names:

```text
customer-churn-mlops-pipeline
production-ready-churn-ml-pipeline
end-to-end-mlops-churn
mlops-churn-pipeline-airflow-mlflow
```

---

## 3. Project Title

```text
Customer Churn MLOps Pipeline with Airflow and MLflow
```

---

## 4. Objective

Create a reproducible machine learning pipeline that can:

1. Load and validate customer churn data
2. Preprocess tabular features
3. Train multiple classification models
4. Track experiments with MLflow
5. Evaluate model performance
6. Register the best model
7. Run batch inference using the registered model
8. Generate basic monitoring reports for pipeline maintenance
9. Orchestrate training and inference workflows using Airflow DAGs

---

## 5. Dataset

Use the Kaggle dataset:

```text
Telco Customer Churn
```

Expected target column:

```text
Churn
```

Expected problem type:

```text
Binary classification
```

The dataset contains customer-level information such as:

- Demographics
- Account information
- Contract type
- Payment method
- Internet service
- Monthly charges
- Total charges
- Churn status

---

## 6. Main Use Case

The business objective is to predict whether a customer is likely to churn.

The technical objective is to demonstrate a maintainable MLOps pipeline.

The project should simulate a production-like batch ML workflow:

```text
Raw data
→ validation
→ preprocessing
→ model training
→ experiment tracking
→ model evaluation
→ model registration
→ batch prediction
→ monitoring report
```

---

## 7. Target Users

This project is intended for:

- AI Engineer portfolio
- Machine Learning Engineer portfolio
- Data Scientist learning MLOps
- Beginner MLOps project using Airflow and MLflow
- Recruiters or technical reviewers evaluating practical ML pipeline skills

---

## 8. Success Criteria

The project is considered complete when the following are working:

1. The project can be launched locally using Docker Compose.
2. Airflow UI is available locally.
3. MLflow tracking UI is available locally.
4. A training DAG can run successfully from Airflow.
5. A batch inference DAG can run successfully from Airflow.
6. MLflow logs parameters, metrics, artifacts, and trained models.
7. The best model is registered in MLflow.
8. Batch predictions are generated and saved as a CSV file.
9. Monitoring report is generated.
10. README clearly explains how to run the project.

---

## 9. Tech Stack

### Core

```text
Python 3.10+
Apache Airflow
MLflow
Scikit-learn
Pandas
NumPy
PyYAML
Joblib
Matplotlib
```

### Optional

```text
XGBoost or LightGBM
Great Expectations or Pandera
Evidently AI
PostgreSQL
MinIO
```

For the first version, keep the project lightweight and use local file storage unless Docker Compose already includes PostgreSQL.

---

## 10. Recommended Project Structure

```text
airflow-mlflow-churn-prediction/
│
├── dags/
│   ├── churn_training_pipeline.py
│   └── churn_batch_inference_pipeline.py
│
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── register_model.py
│   ├── batch_predict.py
│   ├── monitor.py
│   └── utils.py
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── inference/
│   └── predictions/
│
├── artifacts/
│   ├── reports/
│   ├── plots/
│   └── monitoring/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_baseline_model.ipynb
│
├── tests/
│   ├── test_data_validation.py
│   ├── test_preprocessing.py
│   └── test_train.py
│
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 11. Configuration File

Create:

```text
configs/config.yaml
```

Suggested content:

```yaml
project:
  name: customer_churn_mlops
  random_state: 42

data:
  raw_path: data/raw/Telco-Customer-Churn.csv
  processed_train_path: data/processed/train.csv
  processed_test_path: data/processed/test.csv
  inference_input_path: data/inference/new_customers.csv
  prediction_output_path: data/predictions/churn_predictions.csv

target:
  column: Churn
  positive_label: Yes
  negative_label: No

model:
  registered_model_name: churn_prediction_model
  experiment_name: customer_churn_experiment
  metric_for_selection: roc_auc

training:
  test_size: 0.2
  models:
    - logistic_regression
    - random_forest
    - gradient_boosting

monitoring:
  report_path: artifacts/monitoring/monitoring_report.json
  missing_value_threshold: 0.1
  drift_warning_threshold: 0.2
```

---

## 12. Data Validation Requirements

Create:

```text
src/data_validation.py
```

The validation step should check:

1. File exists
2. Required columns exist
3. Target column exists
4. No duplicated customer IDs
5. Missing value ratio per column
6. Target has only valid labels
7. `TotalCharges` can be converted to numeric
8. Dataset has at least one row

Expected output:

```text
artifacts/reports/data_validation_report.json
```

If validation fails, the script should raise an error so that Airflow marks the task as failed.

---

## 13. Preprocessing Requirements

Create:

```text
src/preprocessing.py
```

The preprocessing step should:

1. Load raw CSV
2. Convert `TotalCharges` to numeric
3. Handle missing values
4. Drop `customerID`
5. Convert target `Churn` to binary:
   - Yes → 1
   - No → 0
6. Split data into train and test sets
7. Apply preprocessing pipeline:
   - Numeric columns: median imputation + scaling
   - Categorical columns: most frequent imputation + one-hot encoding
8. Save processed train/test files if needed
9. Save preprocessing object using Joblib

Expected output:

```text
artifacts/preprocessor.joblib
data/processed/train.csv
data/processed/test.csv
```

---

## 14. Model Training Requirements

Create:

```text
src/train.py
```

Train at least the following models:

1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

For each model, log the following to MLflow:

### Parameters

```text
model_name
random_state
test_size
model-specific hyperparameters
```

### Metrics

```text
accuracy
precision
recall
f1
roc_auc
```

### Artifacts

```text
classification_report.json
confusion_matrix.png
feature_importance.png if available
```

### Model

Log the model using:

```python
mlflow.sklearn.log_model(...)
```

The script should select the best model based on ROC-AUC.

---

## 15. Evaluation Requirements

Create:

```text
src/evaluate.py
```

The evaluation module should compute:

```text
accuracy
precision
recall
f1_score
roc_auc
confusion_matrix
classification_report
```

It should return a Python dictionary containing all key metrics.

---

## 16. Model Registry Requirements

Create:

```text
src/register_model.py
```

The registry step should:

1. Search MLflow runs under the configured experiment
2. Identify the best run using ROC-AUC
3. Register the best model as:

```text
churn_prediction_model
```

4. Add model description or tags if possible:

```text
stage: candidate
problem_type: binary_classification
dataset: telco_customer_churn
```

Do not require production stage transition in the first version unless MLflow version supports it cleanly.

---

## 17. Batch Inference Requirements

Create:

```text
src/batch_predict.py
```

The batch inference step should:

1. Load latest registered model from MLflow
2. Load new customer data from:

```text
data/inference/new_customers.csv
```

3. Apply the same preprocessing logic
4. Generate:

```text
churn_prediction
churn_probability
```

5. Save output to:

```text
data/predictions/churn_predictions.csv
```

Expected output columns:

```text
customerID
churn_prediction
churn_probability
prediction_timestamp
```

---

## 18. Monitoring Requirements

Create:

```text
src/monitor.py
```

The monitoring step should generate a simple JSON report containing:

1. Number of prediction rows
2. Missing value rate by column
3. Average churn probability
4. Percentage of customers predicted as churn
5. Prediction timestamp
6. Warning if missing value rate exceeds threshold
7. Warning if average churn probability is unusually high or low

Expected output:

```text
artifacts/monitoring/monitoring_report.json
```

Example report:

```json
{
  "num_rows": 100,
  "average_churn_probability": 0.37,
  "predicted_churn_rate": 0.28,
  "missing_value_rate": {
    "MonthlyCharges": 0.0,
    "TotalCharges": 0.02
  },
  "warnings": [],
  "created_at": "2026-06-12T10:00:00"
}
```

---

## 19. Airflow DAG Requirements

### DAG 1: Training Pipeline

Create:

```text
dags/churn_training_pipeline.py
```

DAG name:

```text
churn_training_pipeline
```

Tasks:

```text
validate_data
preprocess_data
train_models
register_best_model
```

Task dependency:

```text
validate_data >> preprocess_data >> train_models >> register_best_model
```

Schedule:

```text
None
```

The DAG should be manually triggerable from Airflow UI.

---

### DAG 2: Batch Inference Pipeline

Create:

```text
dags/churn_batch_inference_pipeline.py
```

DAG name:

```text
churn_batch_inference_pipeline
```

Tasks:

```text
validate_inference_data
run_batch_prediction
generate_monitoring_report
```

Task dependency:

```text
validate_inference_data >> run_batch_prediction >> generate_monitoring_report
```

Schedule:

```text
None
```

The DAG should be manually triggerable from Airflow UI.

---

## 20. MLflow Requirements

MLflow tracking URI should be configurable through environment variables.

Example:

```text
MLFLOW_TRACKING_URI=http://mlflow:5000
```

MLflow UI should be accessible locally at:

```text
http://localhost:5000
```

Airflow UI should be accessible locally at:

```text
http://localhost:8080
```

---

## 21. Docker Compose Requirements

Create:

```text
docker-compose.yml
```

The Docker Compose setup should include:

1. Airflow webserver
2. Airflow scheduler
3. MLflow tracking server
4. Shared volume for project files
5. Optional PostgreSQL database

Minimum services:

```text
airflow-webserver
airflow-scheduler
mlflow
```

Recommended ports:

```text
Airflow: 8080
MLflow: 5000
```

---

## 22. README Requirements

Create a professional README with the following sections:

```text
# Customer Churn MLOps Pipeline with Airflow and MLflow

## Overview
## Business Problem
## MLOps Architecture
## Dataset
## Project Structure
## Pipeline Design
## Airflow DAGs
## MLflow Experiment Tracking
## Model Training
## Batch Inference
## Monitoring
## How to Run Locally
## Example Outputs
## Future Improvements
```

README should include this architecture diagram in text form:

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

---

## 23. Testing Requirements

Create basic unit tests for:

```text
data validation
preprocessing
metric calculation
prediction output schema
```

Use:

```text
pytest
```

Example tests:

1. `test_required_columns_exist`
2. `test_target_mapping`
3. `test_preprocessor_output_shape`
4. `test_metrics_are_between_zero_and_one`
5. `test_prediction_output_contains_required_columns`

---

## 24. Git Ignore Requirements

Create `.gitignore` and exclude:

```text
__pycache__/
*.pyc
.env
.venv/
mlruns/
data/raw/*.csv
data/processed/*.csv
data/predictions/*.csv
artifacts/
*.joblib
.DS_Store
```

Do not commit raw Kaggle data unless necessary.

---

## 25. Environment Variables

Create:

```text
.env.example
```

Suggested content:

```text
MLFLOW_TRACKING_URI=http://mlflow:5000
AIRFLOW_UID=50000
PYTHONPATH=/opt/airflow
```

---

## 26. Commands to Support

The project should support the following commands:

### Start services

```bash
docker compose up -d
```

### Stop services

```bash
docker compose down
```

### Run tests

```bash
pytest tests/
```

### Run training manually

```bash
python src/train.py
```

### Run batch inference manually

```bash
python src/batch_predict.py
```

---

## 27. Acceptance Criteria for Coding Agent

The coding agent should complete the project when all of the following are true:

- [ ] Repository structure is created correctly
- [ ] Config file exists and is used by scripts
- [ ] Data validation script works
- [ ] Preprocessing script works
- [ ] Training script logs experiments to MLflow
- [ ] At least 3 models are trained
- [ ] Best model is selected by ROC-AUC
- [ ] Best model is registered in MLflow
- [ ] Airflow training DAG works
- [ ] Airflow batch inference DAG works
- [ ] Batch prediction CSV is generated
- [ ] Monitoring JSON report is generated
- [ ] README is complete and professional
- [ ] Tests pass using pytest
- [ ] Docker Compose can start Airflow and MLflow

---

## 28. Future Improvements

After the first version is complete, improve the project by adding:

1. Great Expectations or Pandera for stronger data validation
2. Evidently AI for proper drift monitoring
3. Hyperparameter tuning with Optuna
4. Model promotion workflow
5. CI/CD with GitHub Actions
6. FastAPI model serving endpoint
7. Model retraining trigger based on drift
8. PostgreSQL or MinIO as artifact backend
9. Streamlit dashboard for prediction monitoring

---

## 29. Important Implementation Notes

Keep the first version simple and stable.

Do not over-engineer.

Prioritize:

```text
working pipeline > complex architecture
clear README > too many features
reproducibility > perfect model accuracy
MLOps demonstration > model performance only
```

The project should clearly show that the author understands how to maintain an AI/ML pipeline, not only how to train a model.

---

## 30. Expected Portfolio Message

The final GitHub repository should communicate the following:

```text
This project demonstrates an end-to-end maintainable machine learning pipeline for customer churn prediction. It uses Apache Airflow for workflow orchestration and MLflow for experiment tracking and model registry. The pipeline includes data validation, preprocessing, model training, model evaluation, batch inference, and basic monitoring for ML pipeline maintenance.
```
