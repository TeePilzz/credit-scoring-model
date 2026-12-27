import numpy as np
import pandas as pd
import pandera as pa
import pytest

from src.data.validation import validate_dataframe
from src.features.build_features import add_features
from src.models.train import compute_metrics


def _sample_df():
    return pd.DataFrame(
        [
            {
                "LIMIT_BAL": 50000.0,
                "SEX": 1,
                "EDUCATION": 2,
                "MARRIAGE": 1,
                "AGE": 35,
                "PAY_0": 0,
                "PAY_2": 0,
                "BILL_AMT1": 10000.0,
                "BILL_AMT2": 8000.0,
                "PAY_AMT1": 2000.0,
                "PAY_AMT2": 2000.0,
                "default.payment.next.month": 0,
            }
        ]
    )


def test_add_features():
    df = add_features(_sample_df())
    assert "UTILIZATION_RATE" in df.columns
    assert "AGE_GROUP" in df.columns
    assert df["AGE_GROUP"].iloc[0] == "26-35"
    assert df["BILL_AMT_MEAN"].iloc[0] == 9000.0


def test_validation_passes_on_valid_data():
    df = _sample_df()
    validated = validate_dataframe(df)
    assert len(validated) == 1


def test_validation_fails_on_anomaly():
    bad_df = _sample_df()
    bad_df.loc[0, "AGE"] = 250  # аномальный возраст
    bad_df.loc[0, "LIMIT_BAL"] = -500.0  # отрицательный лимит
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(bad_df)


def test_compute_metrics():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0])
    y_proba = np.array([0.1, 0.9, 0.2, 0.4])
    metrics = compute_metrics(y_true, y_pred, y_proba)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
