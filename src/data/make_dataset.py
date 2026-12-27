import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.validation import validate_dataframe
from src.features.build_features import add_features

DATASET_URL = (
    "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Default-Prediction/"
    "master/UCI_Credit_Card.csv"
)


import kagglehub
from kagglehub import KaggleDatasetAdapter


def download_if_needed(raw_path: str):
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    if not os.path.exists(raw_path):
        print(f"Скачиваем датасет с Kaggle в {raw_path}...")
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "uciml/default-of-credit-card-clients-dataset",
            "UCI_Credit_Card.csv",
        )
        df.to_csv(raw_path, index=False)


def prepare_data(raw_path: str, output_dir: str):
    download_if_needed(raw_path)
    df = pd.read_csv(raw_path)

    # Первичная очистка: удаляем ID и дубликаты
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    df = df.drop_duplicates()

    # Валидация входящих данных
    df = validate_dataframe(df)

    # Feature Engineering
    df = add_features(df)

    os.makedirs(output_dir, exist_ok=True)
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["default.payment.next.month"],
    )

    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    print(f"[OK] Сохранено: train={len(train_df)}, test={len(test_df)} в {output_dir}")


if __name__ == "__main__":
    raw_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/UCI_Credit_Card.csv"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "data/processed"
    prepare_data(raw_path, output_dir)
