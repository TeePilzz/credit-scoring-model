# Credit Scoring PD-Model — MLOps Pipeline

Сквозной автоматизированный пайплайн разработки, тестирования, версионирования и развёртывания модели предсказания вероятности дефолта (PD-модель) на датасете **UCI Default of Credit Card Clients**.

## Результаты лучшей модели (`gb_tuned_gridsearch`)
- **ROC-AUC:** `0.7789`
- **Эксперименты:** 5 прогонов (Logistic Regression, Random Forest, Gradient Boosting + GridSearchCV) залогированы в MLflow (`sqlite:///mlflow.db`) вместе с ROC-кривыми и артефактами моделей.

## Структура проекта
- `src/data/` — загрузка, очистка (`make_dataset.py`) и валидация схемы данных с Pandera (`validation.py`).
- `src/features/` — Feature Engineering (`build_features.py`: агрегаты истории платежей, utilization rate, биннинг возраста).
- `src/models/` — Sklearn Pipeline (`pipeline.py`), обучение с MLflow (`train.py`) и мониторинг дрифта PSI (`monitor_drift.py`).
- `src/api/` — REST API на FastAPI (`app.py`, endpoint `POST /predict`).
- `tests/` — unit-тесты на `pytest` (включая проверку падения валидации на аномалиях).
- `dvc.yaml` — воспроизводимый DVC-пайплайн (`prepare` → `train`).
- `.github/workflows/ci-cd.yml` — GitHub Actions CI (`flake8`, `black`, `pytest`, валидация данных).
- `Dockerfile` — контейнеризация FastAPI-сервиса.

## Быстрый запуск

### 1. Воспроизведение пайплайна (DVC + MLflow)
    pip install -r requirements.txt
    dvc repro
    mlflow ui --backend-store-uri sqlite:///mlflow.db

### 2. Запуск тестов и линтеров
    pytest tests/ -v
    flake8 src tests --max-line-length=100

### 3. Запуск REST API и мониторинга дрифта
    # Локально
    uvicorn src.api.app:app --host 0.0.0.0 --port 8000

    # Или через Docker
    docker build -t credit-scoring-api .
    docker run -p 8000:8000 credit-scoring-api

    # Проверка дрифта (в другом терминале)
    python -m src.models.monitor_drift
