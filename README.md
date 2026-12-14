# Real Estate Price Prediction — Sprint 2

## О проекте

Проект прогнозирования цены квартиры на основе данных о недвижимости:
от разведочного анализа до финальной модели с подбором гиперпараметров.

## Задача

Регрессия: предсказание логарифма цены квартиры (`log_price`) по признакам
площадей, комнат, этажа и бинарных флагов типа жилья.

## Структура проекта

- `notebook.ipynb` — Jupyter Notebook со всеми этапами проекта;
- `run_mlflow.sh` — shell-скрипт для поднятия MLflow-сервисов;
- `requirements.txt` — зависимости для воспроизведения окружения.

## Этапы

1. **EDA** — разведочный анализ, очистка, корреляции и визуализации (залогированы в MLflow).
2. **Базовая модель** — Ridge на ручных признаках: R² = 0.6966.
3. **Генерация признаков** — PolynomialFeatures, KBinsDiscretizer, autofeat,
   собранные в ColumnTransformer + Pipeline. Лучшая модель этапа — CatBoost
   baseline: R² = 0.7613. Все модели залогированы с сигнатурой, окружением
   и артефактами.
4. **Отбор признаков** — два метода из mlxtend (SFS backward и SFS forward)
   сошлись на 9 признаках. CatBoost на отобранных: R² = 0.7557.
5. **Подбор гиперпараметров** — Optuna (TPE, 30 триалов, логирование через
   MLflow Callback) и RandomizedSearchCV. Optuna дала лучший CV R² = 0.7592
   (iterations=800, depth=8, learning_rate≈0.114, l2_leaf_reg≈2.61).
   Финальная модель: R² = {r2_final}.

## MLflow Model Registry

Модель `real_estate_best`, 4 версии:
- v1 — базовая модель (этап 2),
- v2 — после генерации признаков (этап 3),
- v3 — после отбора признаков (этап 4),
- v4 — после подбора гиперпараметров (этап 5, финальная).

## Запуск

```bash
# 1. Поднять MLflow-сервисы
bash run_mlflow.sh

# 2. Установить зависимости
pip install -r requirements.txt

# 3. Открыть ноутбук и выполнить ячейки по порядку
jupyter notebook notebook.ipynb

Артефакты эксперимента хранятся в S3 (Yandex Object Storage).

text

## 3. run_mlflow.sh

```bash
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