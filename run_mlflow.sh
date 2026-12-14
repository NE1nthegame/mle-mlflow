#!/bin/bash
# Скрипт поднятия MLflow tracking server.
# Артефакты — в Yandex Object Storage (S3), бэкенд — локальный SQLite.

export AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}
export AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}

mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root s3://mle-20261114-0eef233c50b7/mlflow
