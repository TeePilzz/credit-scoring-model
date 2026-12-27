import os

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.features.build_features import add_features
from src.models.pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES

app = FastAPI(title="Credit Default Prediction API")

MODEL_PATH = os.getenv("MODEL_PATH", "models/credit_default_model.pkl")
model = joblib.load(MODEL_PATH)


class ClientData(BaseModel):
    LIMIT_BAL: float
    SEX: int
    EDUCATION: int
    MARRIAGE: int
    AGE: int
    PAY_0: int
    PAY_2: int = 0
    PAY_3: int = 0
    PAY_4: int = 0
    PAY_5: int = 0
    PAY_6: int = 0
    BILL_AMT1: float
    BILL_AMT2: float = 0.0
    BILL_AMT3: float = 0.0
    BILL_AMT4: float = 0.0
    BILL_AMT5: float = 0.0
    BILL_AMT6: float = 0.0
    PAY_AMT1: float
    PAY_AMT2: float = 0.0
    PAY_AMT3: float = 0.0
    PAY_AMT4: float = 0.0
    PAY_AMT5: float = 0.0
    PAY_AMT6: float = 0.0


@app.get("/")
def read_root():
    return {"message": "Credit Default Prediction API is alive!"}


@app.post("/predict")
def predict(data: ClientData):
    input_df = pd.DataFrame([data.model_dump()])
    features_df = add_features(input_df)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = features_df[feature_cols]

    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])

    return {
        "default_prediction": prediction,
        "default_probability": round(probability, 4),
    }
