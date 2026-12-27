import joblib
import numpy as np
import pandas as pd
import requests

from src.models.pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES

API_URL = "http://127.0.0.1:8000/predict"


def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0

    expected_counts = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_counts = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    eps = 1e-6
    expected_pct = np.clip(expected_counts, eps, None)
    actual_pct = np.clip(actual_counts, eps, None)

    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def main():
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv").sample(100, random_state=42)

    model = joblib.load("models/credit_default_model.pkl")
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train_probs = model.predict_proba(train_df[feature_cols])[:, 1]

    api_probs = []
    raw_cols = [
        "LIMIT_BAL",
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "AGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6",
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6",
    ]

    for _, row in test_df.iterrows():
        payload = {col: row[col] for col in raw_cols if col in row}
        resp = requests.post(API_URL, json=payload, timeout=5)
        resp.raise_for_status()
        api_probs.append(resp.json()["default_probability"])

    psi_proba = calculate_psi(train_probs, np.array(api_probs))
    psi_limit = calculate_psi(train_df["LIMIT_BAL"].values, test_df["LIMIT_BAL"].values)

    print(f"PSI (Default Probability): {psi_proba:.4f}")
    print(f"PSI (LIMIT_BAL):           {psi_limit:.4f}")
    if psi_proba > 0.2:
        print("[ALERT] Обнаружен значительный дрифт распределений (PSI > 0.2)!")
    else:
        print("[OK] Дрифт в пределах нормы (PSI <= 0.2).")


if __name__ == "__main__":
    main()
