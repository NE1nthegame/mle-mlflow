
import os

import joblib
import numpy as np
import pandas as pd
import psycopg
import mlflow
from sklearn.metrics import (
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from pathlib import Path
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")


from sklearn.model_selection import train_test_split

#Конфигурация

TRACKING_SERVER_HOST = "127.0.0.1"
TRACKING_SERVER_PORT = "5000"

EXPERIMENT_NAME = "real_estate_project"
RUN_NAME = "model_0_registry"
REGISTRY_MODEL_NAME = "real_estate_model"

MODEL_PATH = REPO_ROOT / "models" / "fitted_model.pkl"
X_TEST_PATH = REPO_ROOT / "data" / "X_test.csv"
Y_TEST_PATH = REPO_ROOT / "data" / "y_test.csv"
        

#Подключение к TrackingServer и Registry

mlflow.set_tracking_uri(f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}")
mlflow.set_registry_uri(f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}")
mlflow.set_experiment(EXPERIMENT_NAME)

experiment_id = mlflow.get_experiment_by_name(EXPERIMENT_NAME).experiment_id
print(f"Эксперимент: {EXPERIMENT_NAME} (id={experiment_id})")

#Загрузка модели и данных
model = joblib.load(MODEL_PATH)

X_test = pd.read_csv(X_TEST_PATH)
y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")

print(f"Модель: {type(model).__name__}")
print(f"Тестовая выборка: {X_test.shape[0]} строк, {X_test.shape[1]} признаков")


#Предсказание и метрики на тестовой выборке
prediction = model.predict(X_test)

metrics = {
    "mape": mean_absolute_percentage_error(y_test, prediction),
    "rmse": np.sqrt(mean_squared_error(y_test, prediction)),
    "r2": r2_score(y_test, prediction),
}
print(f"Метрики baseline: {metrics}")

#Регистрация модели в реестре 
signature = mlflow.models.infer_signature(X_test, prediction)
with mlflow.start_run(run_name=RUN_NAME, experiment_id=experiment_id) as run:
    run_id = run.info.run_id

    mlflow.log_params({
        "model_version": "baseline",
        "model_path": MODEL_PATH,
        "model_type": type(model).__name__,
    })
    mlflow.log_metrics(metrics)

    model_info = mlflow.sklearn.log_model(
        model,
        artifact_path="models",
        registered_model_name=REGISTRY_MODEL_NAME,
        signature=signature,
        input_example=X_test[:5],
        metadata={"version": "baseline"},
        pip_requirements="requirements.txt",
    )
    print(f"Модель зарегистрирована: {model_info.model_uri}")
print(f"Этап завершен.")