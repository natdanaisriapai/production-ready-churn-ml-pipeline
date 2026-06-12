# Lightweight image used for the MLflow tracking server.
# (Airflow uses the official apache/airflow image; see docker-compose.yml.)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# MLflow server + the backends it needs. Kept minimal and pinned.
RUN pip install --no-cache-dir \
    mlflow==2.16.2 \
    psycopg2-binary==2.9.9

EXPOSE 5000

# Default command is overridden by docker-compose for the mlflow service.
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
