"""Shared input rules and model preparation for training and prediction."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "insurance.joblib"
TARGET = "TravelInsurance"
NUMERIC = ["Age", "AnnualIncome", "FamilyMembers"]
CATEGORIES = {
    "Employment Type": ["Government Sector", "Private Sector/Self Employed"],
    "GraduateOrNot": ["Yes", "No"],
    "ChronicDiseases": [0, 1],
    "FrequentFlyer": ["Yes", "No"],
    "EverTravelledAbroad": ["Yes", "No"],
}


def read_data(path, training=False):
    """Select only model fields, ignoring the exported CSV row number."""
    data = pd.read_csv(path, skipinitialspace=True)
    required = NUMERIC + list(CATEGORIES)
    if training:
        required.append(TARGET)
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = data[required].copy()
    if data.empty or data[NUMERIC + list(CATEGORIES)].isna().all(axis=1).any():
        raise ValueError("Provide at least one customer and no empty records.")

    for name in NUMERIC:
        values = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(values.dropna()).all() or (values <= 0).any():
            raise ValueError(f"{name} must be positive and finite.")
        if name != "AnnualIncome" and (values.dropna() % 1 != 0).any():
            raise ValueError(f"{name} must be a whole number.")
        data[name] = values

    for name, choices in CATEGORIES.items():
        if name != "ChronicDiseases":
            data[name] = data[name].astype("str").str.strip()
        if not data[name].dropna().isin(choices).all():
            raise ValueError(f"{name} must be one of {choices}.")
    if training and set(data[TARGET]) != {0, 1}:
        raise ValueError("Training labels must contain both 0 and 1 and no blanks.")
    return data


def add_features(data):
    """Capture household resources and a possible curved income effect."""
    result = data.copy()
    result["IncomePerMember"] = data["AnnualIncome"] / data["FamilyMembers"]
    result["IncomeSquared"] = (data["AnnualIncome"] / 1_000_000) ** 2
    return result


def build_pipeline(classifier, engineered=True):
    columns = NUMERIC.copy()
    steps = []
    if engineered:
        steps.append(("features", FunctionTransformer(add_features)))
        columns += ["IncomePerMember", "IncomeSquared"]

    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    prepare = ColumnTransformer([
        ("numbers", numbers, columns),
        ("categories", categories, list(CATEGORIES)),
    ])
    return Pipeline(steps + [("prepare", prepare), ("classifier", classifier)])
