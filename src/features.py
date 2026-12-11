"""Stateless data hygiene and feature engineering for Telco Customer Churn."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

ADDON_SERVICE_COLUMNS: tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

RAW_NUMERIC_COLUMNS: tuple[str, ...] = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)

RAW_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)

ENGINEERED_FEATURES: tuple[str, ...] = (
    "avg_monthly_spend",
    "charge_delta",
    "addon_service_count",
    "is_auto_pay",
)


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leak-free data hygiene to a Telco Churn DataFrame.

    - Drops ``customerID`` if present.
    - Ensures ``tenure``, ``MonthlyCharges``, and ``SeniorCitizen`` are numeric.
    - Converts ``TotalCharges`` with ``pd.to_numeric(..., errors='coerce')``.
    - Fills ``TotalCharges`` NaNs where ``tenure == 0`` with ``0.0``.
    """
    cleaned = df.copy()
    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COLUMN])

    for col in ("SeniorCitizen", "tenure", "MonthlyCharges"):
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
        if "tenure" in cleaned.columns:
            zero_tenure_nan = (cleaned["tenure"] == 0) & cleaned["TotalCharges"].isna()
            cleaned.loc[zero_tenure_nan, "TotalCharges"] = 0.0

    return cleaned


def split_features_target(
    df: pd.DataFrame, target_col: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Clean raw Telco data and separate features ``X`` from binary target ``y``."""
    cleaned = clean_telco_data(df)
    if target_col not in cleaned.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    y_raw = cleaned[target_col]
    if pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.astype(int)
    else:
        y = y_raw.map({"Yes": 1, "No": 0})
        if y.isna().any():
            unknown = y_raw[y.isna()].unique().tolist()
            raise ValueError(f"Unexpected target values in '{target_col}': {unknown}")
        y = y.astype(int)

    X = cleaned.drop(columns=[target_col])
    return X, y


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-engineered features for Telco Customer Churn.

    Engineered features:
    - ``avg_monthly_spend``: ``TotalCharges / tenure`` when ``tenure > 0``,
      else ``MonthlyCharges`` (avoids division by zero for month-0 customers).
    - ``charge_delta``: ``MonthlyCharges - avg_monthly_spend``.
    - ``addon_service_count``: count of active (``'Yes'``) add-on internet services.
    - ``is_auto_pay``: ``1`` if ``PaymentMethod`` is automatic, else ``0``.
    """
    features = clean_telco_data(df)

    tenure = features["tenure"].astype(float)
    monthly = features["MonthlyCharges"].astype(float)
    total = features["TotalCharges"].astype(float)

    avg_spend = np.where(tenure > 0, total / tenure, monthly)
    features["avg_monthly_spend"] = pd.Series(avg_spend, index=features.index, dtype=float)
    features["charge_delta"] = monthly - features["avg_monthly_spend"]

    addon_cols = [col for col in ADDON_SERVICE_COLUMNS if col in features.columns]
    if addon_cols:
        features["addon_service_count"] = (
            features[addon_cols].eq("Yes").sum(axis=1).astype(int)
        )
    else:
        features["addon_service_count"] = 0

    features["is_auto_pay"] = (
        features["PaymentMethod"]
        .astype(str)
        .str.contains("automatic", case=False, na=False)
        .astype(int)
    )

    return features


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying ``engineer_features`` statelessly."""

    def fit(self, X: pd.DataFrame, y: Iterable[int] | None = None) -> TelcoFeatureEngineer:
        """Record input columns if X is a DataFrame; no statistics are learned."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply stateless Telco feature engineering to ``X``."""
        if not isinstance(X, pd.DataFrame):
            if hasattr(self, "feature_names_in_"):
                df = pd.DataFrame(X, columns=self.feature_names_in_)
            else:
                raise TypeError("TelcoFeatureEngineer requires a pandas DataFrame input.")
        else:
            df = X
        return engineer_features(df)

    def get_feature_names_out(
        self, input_features: Iterable[str] | None = None
    ) -> np.ndarray:
        """Return output column names after feature engineering."""
        base = (
            list(input_features)
            if input_features is not None
            else list(getattr(self, "feature_names_in_", RAW_NUMERIC_COLUMNS + RAW_CATEGORICAL_COLUMNS))
        )
        base = [col for col in base if col != ID_COLUMN and col != TARGET_COLUMN]
        for col in ENGINEERED_FEATURES:
            if col not in base:
                base.append(col)
        return np.asarray(base, dtype=object)
