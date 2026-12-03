"""Helper functions shared by the Risk Alert Classifier Streamlit app."""

from pathlib import Path
import json

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

CATEGORIES = {
    "gender": ["Female", "Male", "Other"],
    "region": ["Central", "East", "North", "South", "West", "Unknown"],
    "employment_type": [
        "Salaried",
        "Self-Employed",
        "Unemployed",
        "Retired",
        "Student",
        "Unknown",
    ],
}

RS = 42


def build_feature_row(inputs: dict, columns: list) -> pd.DataFrame:
    """Create one row in the exact feature-column order used for training."""
    row = {}

    for column in columns:
        matched_category = False

        for category in CATEGORIES:
            prefix = category + "_"
            if column.startswith(prefix):
                category_value = column[len(prefix):]
                row[column] = int(inputs[category] == category_value)
                matched_category = True
                break

        if not matched_category:
            row[column] = inputs[column]

    return pd.DataFrame([row], columns=columns)


def predict_probability(artifact: dict, inputs: dict) -> float:
    """Return the model probability for the positive/high-risk class."""
    features = build_feature_row(inputs, artifact["columns"])
    features_scaled = artifact["scaler"].transform(features)
    features_imputed = artifact["imputer"].transform(features_scaled)

    return float(
        artifact["model"].predict_proba(features_imputed)[0, 1]
    )


def fit_fallback(csv_path=None, config_path=None) -> dict:
    """Train the fallback Logistic Regression + SMOTE model."""

    from imblearn.over_sampling import SMOTE
    from sklearn.impute import KNNImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    if csv_path is None:
        csv_path = BASE_DIR / "DATA" / "Risk_Alert_Classifier_Dataset_4600.csv"

    if config_path is None:
        config_path = BASE_DIR / "results" / "final_config.json"

    csv_path = Path(csv_path)
    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    data = pd.read_csv(csv_path)
    data["last_transaction_date"] = pd.to_datetime(
        data["last_transaction_date"]
    )
    data["days_since_last_txn"] = (
        data["last_transaction_date"].max()
        - data["last_transaction_date"]
    ).dt.days

    target = data["risk_status"]
    features = data.drop(
        columns=[
            "risk_status",
            "customer_id",
            "last_transaction_date",
        ]
    )
