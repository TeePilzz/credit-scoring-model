import sys

import pandas as pd
from pandera import Check, Column, DataFrameSchema


def get_credit_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            "LIMIT_BAL": Column(float, Check.greater_than(0), nullable=False, coerce=True),
            "SEX": Column(int, Check.isin([1, 2]), nullable=False, coerce=True),
            "EDUCATION": Column(
                int, Check.isin([0, 1, 2, 3, 4, 5, 6]), nullable=False, coerce=True
            ),
            "MARRIAGE": Column(int, Check.isin([0, 1, 2, 3]), nullable=False, coerce=True),
            "AGE": Column(int, Check.in_range(18, 100), nullable=False, coerce=True),
            "PAY_0": Column(int, Check.in_range(-2, 9), nullable=False, coerce=True),
            "BILL_AMT1": Column(float, nullable=False, coerce=True),
            "PAY_AMT1": Column(
                float, Check.greater_than_or_equal_to(0), nullable=False, coerce=True
            ),
            "default.payment.next.month": Column(
                int, Check.isin([0, 1]), nullable=False, coerce=True
            ),
        },
        strict=False,
    )


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    schema = get_credit_schema()
    return schema.validate(df, lazy=True)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/UCI_Credit_Card.csv"
    df = pd.read_csv(path)
    validate_dataframe(df)
    print(f"[OK] Валидация данных пройдена успешно: {path} ({len(df)} строк)")
