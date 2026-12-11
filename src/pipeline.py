"""Preprocessing ColumnTransformer, pipeline builder, and data splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    ENGINEERED_FEATURES,
    RAW_CATEGORICAL_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    TelcoFeatureEngineer,
    clean_telco_data,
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


CLUSTER_PALETTE: tuple[str, ...] = (
    "#DC2626",  # Highest-risk cluster (crimson)
    "#D97706",  # Moderate-risk cluster (amber)
    "#0F766E",  # Loyal higher-spend cluster (teal)
    "#15803D",  # Low-spend stable cluster (sage)
)


def _derive_cluster_label(
    rank_idx: int,
    mean_prob: float,
    mean_tenure: float,
    mean_monthly: float,
    used_labels: set[str],
) -> str:
    """Create a descriptive cluster name from centroid statistics."""
    if mean_prob >= 0.62:
        base = "High-Risk Early Tenure" if mean_tenure <= 18.0 else "High-Risk Mid-Tenure"
    elif mean_prob >= 0.35:
        base = "Elevated-Risk Mid-Tenure" if mean_tenure > 18.0 else "Moderate-Risk Early Tenure"
    elif mean_monthly >= 55.0 and mean_tenure >= 40.0:
        base = "Loyal High-Spend"
    elif mean_monthly < 45.0:
        base = "Low-Spend Basic"
    else:
        base = "Stable Core"

    candidate = base
    if candidate in used_labels:
        candidate = f"{base} ({rank_idx + 1})"
    used_labels.add(candidate)
    return candidate


def cluster_customer_universe(
    pipeline: Pipeline,
    raw_df: pd.DataFrame,
    optimal_threshold: float,
    n_clusters: int = 4,
    random_state: int = 42,
) -> dict[str, Any]:
    """Project customers into 2D PCA behavioral space and segment via K-Means."""
    df_reset = raw_df.reset_index(drop=True)
    cleaned = clean_telco_data(df_reset)
    features_df = df_reset.drop(columns=["Churn"], errors="ignore")

    features_step = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocessor"]
    X_transformed = np.asarray(
        preprocessor.transform(features_step.transform(features_df)),
        dtype=float,
    )
    probs = pipeline.predict_proba(features_df)[:, 1]

    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X_transformed)

    effective_k = max(1, min(n_clusters, len(df_reset)))
    cluster_matrix = np.column_stack([pca_coords, probs * 3.0])
    kmeans = KMeans(n_clusters=effective_k, random_state=random_state, n_init=10)
    raw_labels = kmeans.fit_predict(cluster_matrix)

    # Order clusters deterministically from highest churn risk to lowest churn risk
    raw_stats: list[tuple[int, float, float, float]] = []
    for raw_id in range(effective_k):
        mask = raw_labels == raw_id
        raw_stats.append(
            (
                raw_id,
                float(probs[mask].mean()),
                float(cleaned.loc[mask, "tenure"].mean()),
                float(cleaned.loc[mask, "MonthlyCharges"].mean()),
            )
        )
    raw_stats.sort(key=lambda item: (-item[1], item[2]))

    cluster_remap: dict[int, int] = {}
    cluster_meta: dict[int, dict[str, str]] = {}
    used_labels: set[str] = set()
    for sorted_id, (raw_id, mean_prob, mean_tenure, mean_monthly) in enumerate(raw_stats):
        cluster_remap[raw_id] = sorted_id
        cluster_meta[sorted_id] = {
            "label": _derive_cluster_label(
                sorted_id, mean_prob, mean_tenure, mean_monthly, used_labels
            ),
            "color": CLUSTER_PALETTE[sorted_id % len(CLUSTER_PALETTE)],
        }

    sorted_cluster_ids = np.array([cluster_remap[int(r)] for r in raw_labels], dtype=int)
    medium_cutoff = max(0.30, optimal_threshold * 0.65)
    risk_tiers = np.where(
        probs >= optimal_threshold,
        "High Risk",
        np.where(probs >= medium_cutoff, "Medium Risk", "Low Risk"),
    )

    churn_col = (
        df_reset["Churn"].astype(str)
        if "Churn" in df_reset.columns
        else pd.Series([""] * len(df_reset))
    )
    customer_ids = (
        df_reset["customerID"].astype(str)
        if "customerID" in df_reset.columns
        else pd.Series([f"ROW-{i + 1}" for i in range(len(df_reset))])
    )

    universe_df = pd.DataFrame(
        {
            "customerID": customer_ids,
            "tenure": cleaned["tenure"].astype(float),
            "MonthlyCharges": cleaned["MonthlyCharges"].astype(float),
            "TotalCharges": cleaned["TotalCharges"].astype(float),
            "Contract": df_reset["Contract"].astype(str),
            "InternetService": df_reset["InternetService"].astype(str),
            "PaymentMethod": df_reset["PaymentMethod"].astype(str),
            "SeniorCitizen": cleaned["SeniorCitizen"].astype(int),
            "Churn": churn_col,
            "churn_probability": np.round(probs, 4),
            "risk_tier": risk_tiers,
            "pc1": np.round(pca_coords[:, 0], 4),
            "pc2": np.round(pca_coords[:, 1], 4),
            "cluster_id": sorted_cluster_ids,
            "cluster_label": [cluster_meta[cid]["label"] for cid in sorted_cluster_ids],
            "cluster_color": [cluster_meta[cid]["color"] for cid in sorted_cluster_ids],
        }
    )

    silhouette = (
        float(silhouette_score(cluster_matrix, sorted_cluster_ids))
        if effective_k > 1 and len(df_reset) > effective_k
        else 0.0
    )

    clusters_summary: list[dict[str, Any]] = []
    for cid in range(effective_k):
        sub = universe_df[universe_df["cluster_id"] == cid]
        actual_rate = (
            float((sub["Churn"] == "Yes").mean())
            if (sub["Churn"] != "").any()
            else None
        )
        clusters_summary.append(
            {
                "cluster_id": cid,
                "label": cluster_meta[cid]["label"],
                "color": cluster_meta[cid]["color"],
                "count": int(len(sub)),
                "mean_tenure": round(float(sub["tenure"].mean()), 1),
                "mean_monthly_charges": round(float(sub["MonthlyCharges"].mean()), 2),
                "mean_probability": round(float(sub["churn_probability"].mean()), 4),
                "actual_churn_rate": round(actual_rate, 4) if actual_rate is not None else None,
                "centroid_pc1": round(float(sub["pc1"].mean()), 4),
                "centroid_pc2": round(float(sub["pc2"].mean()), 4),
                "centroid_prob": round(float(sub["churn_probability"].mean()), 4),
            }
        )

    return {
        "df": universe_df,
        "clusters": clusters_summary,
        "silhouette_score": round(silhouette, 4),
        "explained_variance_ratio": round(float(pca.explained_variance_ratio_.sum()), 4),
        "pca": pca,
        "kmeans": kmeans,
        "cluster_remap": cluster_remap,
        "cluster_meta": cluster_meta,
    }


def project_customer_to_universe(
    pipeline: Pipeline,
    customer: dict[str, Any],
    prob: float,
    clustering_artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Project a single customer into the fitted PCA + K-Means 3D universe."""
    input_df = pd.DataFrame([customer])
    X_t = np.asarray(
        pipeline.named_steps["preprocessor"].transform(
            pipeline.named_steps["features"].transform(input_df)
        ),
        dtype=float,
    )
    pca_pt = clustering_artifacts["pca"].transform(X_t)[0]
    raw_label = int(
        clustering_artifacts["kmeans"].predict(
            np.array([[pca_pt[0], pca_pt[1], prob * 3.0]], dtype=float)
        )[0]
    )
    cid = clustering_artifacts["cluster_remap"][raw_label]
    meta = clustering_artifacts["cluster_meta"][cid]
    return {
        "pc1": round(float(pca_pt[0]), 4),
        "pc2": round(float(pca_pt[1]), 4),
        "cluster_id": cid,
        "cluster_label": meta["label"],
        "cluster_color": meta["color"],
    }
