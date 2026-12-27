import json
import os

import joblib
import matplotlib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV

from src.models.pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES, create_pipeline

matplotlib.use("Agg")

TARGET_COL = "default.payment.next.month"


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def save_roc_curve(y_true, y_proba, auc_score: float, out_path: str):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_score:.4f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Credit Default PD Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    os.makedirs("models", exist_ok=True)
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    experiments = [
        ("logreg_default", "logistic_regression", {"C": 1.0}),
        ("logreg_c01", "logistic_regression", {"C": 0.1}),
        ("rf_depth6", "random_forest", {"n_estimators": 100, "max_depth": 6}),
        ("rf_depth10", "random_forest", {"n_estimators": 150, "max_depth": 10}),
        ("gb_tuned_gridsearch", "gradient_boosting", {}),
    ]

    best_auc = -1.0
    best_model = None
    best_metrics = {}
    best_name = ""

    for run_name, model_name, params in experiments:
        with mlflow.start_run(run_name=run_name):
            if run_name == "gb_tuned_gridsearch":
                base_pipe = create_pipeline("gradient_boosting")
                grid = GridSearchCV(
                    base_pipe,
                    param_grid={
                        "classifier__n_estimators": [50, 100],
                        "classifier__learning_rate": [0.05, 0.1],
                        "classifier__max_depth": [3, 4],
                    },
                    scoring="roc_auc",
                    cv=3,
                    n_jobs=-1,
                )
                grid.fit(X_train, y_train)
                model = grid.best_estimator_
                mlflow.log_params(grid.best_params_)
            else:
                model = create_pipeline(model_name, **params)
                model.fit(X_train, y_train)
                mlflow.log_params(params)

            mlflow.log_param("model_type", model_name)

            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)
            metrics = compute_metrics(y_test, y_pred, y_proba)

            mlflow.log_metrics(metrics)

            roc_path = f"models/roc_{run_name}.png"
            save_roc_curve(y_test, y_proba, metrics["roc_auc"], roc_path)
            mlflow.log_artifact(roc_path)
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")

            print(f"[{run_name}] ROC-AUC={metrics['roc_auc']:.4f}, F1={metrics['f1_score']:.4f}")

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_model = model
                best_metrics = metrics
                best_name = run_name

    joblib.dump(best_model, "models/credit_default_model.pkl")
    best_metrics["best_model"] = best_name
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    print(
        f"\n[OK] Лучшая модель ({best_name}, AUC={best_auc:.4f}) "
        "сохранена в models/credit_default_model.pkl"
    )


if __name__ == "__main__":
    main()
