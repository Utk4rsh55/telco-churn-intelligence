"""Preprocessing ColumnTransformer, pipeline builder, and data splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    ENGINEERED_FEATURES,
    RAW_CATEGORICAL_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    TelcoFeatureEngineer,
    split_features_target,
)

DEFAULT_DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

NUMERIC_FEATURES: tuple[str, ...] = (*RAW_NUMERIC_COLUMNS, *ENGINEERED_FEATURES)
CATEGORICAL_FEATURES: tuple[str, ...] = RAW_CATEGORICAL_COLUMNS


def load_and_split_data(
    data_path: str | Path = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load the Telco CSV, apply leak-free data hygiene, and perform a stratified split.

    Runs ``train_test_split(..., stratify=y, random_state=42)`` before any
    preprocessing transformers are fitted.
    """
    df = pd.read_csv(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric and categorical Telco features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(numeric_features)),
            ("cat", categorical_transformer, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(
    model: Any | None = None,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> Pipeline:
    """Build an unfitted full pipeline: feature engineering -> ColumnTransformer -> model."""
    steps: list[tuple[str, Any]] = [
        ("features", TelcoFeatureEngineer()),
        (
            "preprocessor",
            build_preprocessor(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            ),
        ),
    ]
    if model is not None:
        steps.append(("classifier", model))

    return Pipeline(steps=steps)
