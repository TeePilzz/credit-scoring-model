from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    "BILL_AMT1",
    "PAY_AMT1",
    "BILL_AMT_MEAN",
    "PAY_AMT_MEAN",
    "PAY_TO_BILL_RATIO",
    "UTILIZATION_RATE",
    "MAX_DELAY",
    "DELAY_MONTHS_COUNT",
]

CATEGORICAL_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "AGE_GROUP",
]


def create_pipeline(model_name: str = "gradient_boosting", **model_params) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    if model_name == "logistic_regression":
        clf = LogisticRegression(max_iter=1000, random_state=42, **model_params)
    elif model_name == "random_forest":
        clf = RandomForestClassifier(random_state=42, n_jobs=-1, **model_params)
    elif model_name == "gradient_boosting":
        clf = GradientBoostingClassifier(random_state=42, **model_params)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ]
    )
