import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создаёт агрегированные признаки из истории платежей и биннинг возраста."""
    df = df.copy()

    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7) if f"BILL_AMT{i}" in df.columns]
    pay_cols = [f"PAY_AMT{i}" for i in range(1, 7) if f"PAY_AMT{i}" in df.columns]
    status_cols = [
        c for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] if c in df.columns
    ]

    if bill_cols:
        df["BILL_AMT_MEAN"] = df[bill_cols].mean(axis=1)
        df["BILL_AMT_MAX"] = df[bill_cols].max(axis=1)
    if pay_cols:
        df["PAY_AMT_MEAN"] = df[pay_cols].mean(axis=1)
        df["PAY_AMT_SUM"] = df[pay_cols].sum(axis=1)
    if bill_cols and pay_cols:
        df["PAY_TO_BILL_RATIO"] = df["PAY_AMT_SUM"] / (df[bill_cols].sum(axis=1).abs() + 1.0)
    if status_cols:
        df["MAX_DELAY"] = df[status_cols].max(axis=1)
        df["DELAY_MONTHS_COUNT"] = (df[status_cols] > 0).sum(axis=1)

    if "LIMIT_BAL" in df.columns and "BILL_AMT1" in df.columns:
        df["UTILIZATION_RATE"] = df["BILL_AMT1"] / (df["LIMIT_BAL"] + 1.0)

    if "AGE" in df.columns:
        df["AGE_GROUP"] = pd.cut(
            df["AGE"],
            bins=[17, 25, 35, 45, 60, 120],
            labels=["18-25", "26-35", "36-45", "46-60", "60+"],
        ).astype(str)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df
