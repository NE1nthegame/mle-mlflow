# mle-mlflow — MLflow Tracking Server и Model Registry

Поднимаем MLflow-сервер (backend — PostgreSQL, артефакты — S3),
регистрируем baseline-модель.

## Структура проекта

- `mlflow_server/start_mlflow.sh` — запуск MLflow Tracking Server;
- `mlflow_server/register_baseline.py` — загрузка baseline-модели, расчёт
  метрик на тестовой выборке, логирование в MLflow и регистрация модели;
- `models/fitted_model.pkl` — обученная baseline-модель
  (Pipeline: OneHotEncoder + StandardScaler + LinearRegression);
- `data/X_test.csv`, `data/y_test.csv` — тестовая выборка (20% данных,
  сплит с random_state=42);
- `requirements.txt` — зависимости.

## Поднять MLflow-сервисы

1. Создайте и активируйте виртуальное окружение:

   ```bash
   python -m venv .venv_mle_mlflow
   source .venv_mle_mlflow/bin/activate
   pip install -r requirements.txt
