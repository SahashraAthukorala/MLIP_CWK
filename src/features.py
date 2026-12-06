"""
features.py - Feature engineering and the preprocessing part of the ML pipeline

"""
from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

# Q3.3 Feature crossing: new features justified by domain insight
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Add new features to the raw input data"""
    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # Consistency fix repeated here so raw API inputs get the same treatment
        if {"temp", "temp_min", "temp_max"}.issubset(X.columns):
            bad = (X["temp"] < X["temp_min"] - 0.01) | (X["temp"] > X["temp_max"] + 0.01)
            X.loc[bad, "temp"] = (X.loc[bad, "temp_min"] + X.loc[bad, "temp_max"]) / 2
        # astype(str): API requests may send None, which must not crash the string join
        X["location_time"] = X["location"].astype(str) + "_" + X["location_part_of_day"].astype(str)
        X["load_ratio"] = X["on_train_bookings"] / (X["on_train_forecast"] + 1)
        return X


# Q3.1 missing data
# Q3.2 encoding & scaling 
# Q3.4 feature selection
def build_preprocessor() -> ColumnTransformer:
    """Preprocess the features: impute, scale, encode, and select"""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, config.NUMERIC_FEATURES),
         ("cat", categorical, config.CATEGORICAL_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# Q4.1 Reproducible ML pipeline
def build_pipeline(model) -> Pipeline:
    """The full, reproducible pipeline: raw rows in -> probability out."""
    return Pipeline([
        ("features", FeatureBuilder()),
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])
