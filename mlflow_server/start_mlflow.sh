#!/bin/bash

source "$(dirname "$0")/../.env"

set -e

export MLFLOW_SQLALCHEMYSTORE_POOLCLASS=NullPool
export MLFLOW_S3_ENDPOINT_URL=https://storage.yandexcloud.net
export AWS_DEFAULT_REGION=ru-central1
export MLFLOW_S3_BUCKET=$S3_BUCKET_NAME
DB_URI="postgresql://mle_20261203_0eef233c50b7:Aa9_0oU3uZoimvRqFTuP_-Ow9R9ZCR9FvcCZEB_xf4E@rc1a-ildgsfcpc9jhav5p.mdb.yandexcloud.net:6432/mle_20261203_0eef233c50b7"

mlflow server \
    --backend-store-uri "$DB_URI" \
    --registry-store-uri "$DB_URI" \
    --default-artifact-root s3://mle-20261114-0eef233c50b7/mlflow/ \
    --no-serve-artifacts \
    --workers 1 \
    --host 0.0.0.0 \
    --port 5000
