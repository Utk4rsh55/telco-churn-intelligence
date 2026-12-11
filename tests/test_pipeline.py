"""Automated tests for data hygiene, feature engineering, pipeline, and artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from app.streamlit_app import (
    build_3d_universe_figure,
    classify_risk_and_action,
    compute_shap_drivers,
    load_3d_universe_bundle,
    load_3d_universe_data,
)
from src.pipeline import project_customer_to_universe

from src.features import (
    ENGINEERED_FEATURES,
    TelcoFeatureEngineer,
    clean_telco_data,
    engineer_features,
    split_features_target,
)
from src.pipeline import (
    DEFAULT_DATA_PATH,
    build_pipeline,
    build_preprocessor,
    load_and_split_data,
)
from src.train import compute_business_cost, find_optimal_threshold


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "0001-AAAA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 10,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 80.0,
                "TotalCharges": "750.0",
                "Churn": "Yes",
            },
            {
                "customerID": "0002-BBBB",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 45.5,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "0003-CCCC",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 24,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 25.0,
                "TotalCharges": "600.0",
                "Churn": "No",
            },
        ]
    )


def test_clean_telco_data_drops_id_and_handles_zero_tenure_total_charges() -> None:
    raw = _make_sample_df()
    original_cols = list(raw.columns)

    cleaned = clean_telco_data(raw)

    assert list(raw.columns) == original_cols  # no in-place mutation
    assert "customerID" not in cleaned.columns
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[0, "TotalCharges"] == pytest.approx(750.0)
    assert cleaned.loc[1, "TotalCharges"] == pytest.approx(0.0)
    assert cleaned["TotalCharges"].isna().sum() == 0


def test_split_features_target_maps_binary_labels() -> None:
    raw = _make_sample_df()
    X, y = split_features_target(raw)

    assert "Churn" not in X.columns
    assert "customerID" not in X.columns
    assert y.tolist() == [1, 0, 0]


def test_split_features_target_rejects_unknown_labels() -> None:
    raw = _make_sample_df()
    raw.loc[0, "Churn"] = "Maybe"

    with pytest.raises(ValueError, match="Unexpected target values"):
        split_features_target(raw)


def test_engineer_features_computes_domain_columns_accurately() -> None:
    raw = _make_sample_df().drop(columns=["Churn"])
    feats = engineer_features(raw)

    for col in ENGINEERED_FEATURES:
        assert col in feats.columns

    # Row 0: tenure=10, TotalCharges=750, MonthlyCharges=80 -> avg=75, delta=5, addons=3, auto_pay=0
    assert feats.loc[0, "avg_monthly_spend"] == pytest.approx(75.0)
    assert feats.loc[0, "charge_delta"] == pytest.approx(5.0)
    assert feats.loc[0, "addon_service_count"] == 3
    assert feats.loc[0, "is_auto_pay"] == 0

    # Row 1: tenure=0, TotalCharges=' '->0 -> avg=MonthlyCharges=45.5, delta=0.0, addons=0, auto_pay=1
    assert feats.loc[1, "avg_monthly_spend"] == pytest.approx(45.5)
    assert feats.loc[1, "charge_delta"] == pytest.approx(0.0)
    assert feats.loc[1, "addon_service_count"] == 0
    assert feats.loc[1, "is_auto_pay"] == 1

    # Row 2: 'No internet service' should count as 0 addons; credit card auto -> 1
    assert feats.loc[2, "avg_monthly_spend"] == pytest.approx(25.0)
    assert feats.loc[2, "charge_delta"] == pytest.approx(0.0)
    assert feats.loc[2, "addon_service_count"] == 0
    assert feats.loc[2, "is_auto_pay"] == 1


def test_telco_feature_engineer_transformer() -> None:
    raw = _make_sample_df().drop(columns=["Churn"])
    transformer = TelcoFeatureEngineer()
    transformed = transformer.fit_transform(raw)
    out_names = list(transformer.get_feature_names_out())

    assert isinstance(transformed, pd.DataFrame)
    for col in ENGINEERED_FEATURES:
        assert col in transformed.columns
        assert col in out_names
    assert "customerID" not in out_names


def test_build_preprocessor_and_pipeline_handles_unseen_categories() -> None:
    df = pd.concat([_make_sample_df(), _make_sample_df()], ignore_index=True)
    X, y = split_features_target(df)

    preprocessor = build_preprocessor()
    assert preprocessor is not None

    pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=500, random_state=42))
    pipe.fit(X, y)

    unseen = _make_sample_df().drop(columns=["Churn"]).iloc[[0]].copy()
    unseen["PaymentMethod"] = "Crypto wallet"
    unseen["TotalCharges"] = " "
    unseen["tenure"] = 0

    probs = pipe.predict_proba(unseen)
    assert probs.shape == (1, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert probs.sum() == pytest.approx(1.0)


def test_load_and_split_data_stratified_80_20() -> None:
    if not DEFAULT_DATA_PATH.exists():
        pytest.skip("Raw dataset not present")

    X_train, X_test, y_train, y_test = load_and_split_data(DEFAULT_DATA_PATH)

    assert len(X_train) == 5634
    assert len(X_test) == 1409
    assert "customerID" not in X_train.columns
    assert "customerID" not in X_test.columns
    assert X_train["TotalCharges"].isna().sum() == 0
    assert X_test["TotalCharges"].isna().sum() == 0
    assert abs(y_train.mean() - y_test.mean()) < 0.002


def test_business_cost_and_optimal_threshold() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])  # tp=1, fn=1, fp=1, tn=1
    cost = compute_business_cost(y_true, y_pred)

    # 65 * FN(1) + 15 * (TP(1) + FP(1)) = 65 + 30 = 95
    assert cost["total_cost"] == pytest.approx(95.0)

    probs = np.array([0.85, 0.30, 0.25, 0.05])
    opt_thresh, best_stats = find_optimal_threshold(y_true, probs)
    assert 0.05 <= opt_thresh <= 0.95
    assert best_stats["total_cost"] <= 95.0


def test_saved_model_and_metrics_artifacts() -> None:
    pipeline_path = Path("models/churn_pipeline.joblib")
    metrics_path = Path("models/metrics.json")
    if not pipeline_path.exists() or not metrics_path.exists():
        pytest.skip("Trained artifacts not generated yet")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for key in (
        "selected_model",
        "optimal_threshold",
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "cv_results",
        "test_results",
    ):
        assert key in metrics

    pipeline = joblib.load(pipeline_path)
    sample = _make_sample_df().drop(columns=["Churn"])
    probs = pipeline.predict_proba(sample)
    assert probs.shape == (3, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_compute_shap_drivers_linear_and_tree_explainers() -> None:
    df = pd.concat([_make_sample_df(), _make_sample_df()], ignore_index=True)
    X, y = split_features_target(df)
    row = X.iloc[[0]]

    lr_pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=500, random_state=42))
    lr_pipe.fit(X, y)
    bg = lr_pipe.named_steps["preprocessor"].transform(lr_pipe.named_steps["features"].transform(X))
    lr_drivers = compute_shap_drivers(lr_pipe, row, background_transformed=bg, top_n=5)
    assert len(lr_drivers) == 5
    assert {"feature", "shap_value", "abs_shap", "effect"} <= set(lr_drivers.columns)
    assert np.all(np.isfinite(lr_drivers["shap_value"]))

    rf_pipe = build_pipeline(RandomForestClassifier(n_estimators=10, class_weight="balanced", random_state=42))
    rf_pipe.fit(X, y)
    rf_drivers = compute_shap_drivers(rf_pipe, row, top_n=5)
    assert len(rf_drivers) == 5
    assert np.all(np.isfinite(rf_drivers["shap_value"]))


def test_classify_risk_and_action() -> None:
    high_row = {
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "InternetService": "Fiber optic",
        "TechSupport": "No",
        "OnlineSecurity": "No",
        "tenure": 2,
    }
    risk, action = classify_risk_and_action(0.72, 0.51, high_row)
    assert risk == "High Risk"
    assert "$15" in action

    low_risk, low_action = classify_risk_and_action(0.12, 0.51, high_row)
    assert low_risk == "Low Risk"
    assert "$0" in low_action


def test_streamlit_3d_universe_builder() -> None:
    pipeline_path = Path("models/churn_pipeline.joblib")
    if not pipeline_path.exists() or not DEFAULT_DATA_PATH.exists():
        pytest.skip("Saved model or dataset not present")

    pipeline = joblib.load(pipeline_path)
    universe_df = load_3d_universe_data(
        pipeline,
        optimal_threshold=0.51,
        data_path=DEFAULT_DATA_PATH,
        sample_size=60,
    )
    assert universe_df is not None
    assert len(universe_df) == 60
    assert {"tenure", "MonthlyCharges", "churn_probability", "risk_tier"} <= set(universe_df.columns)

    current_customer = {
        "tenure": 2,
        "MonthlyCharges": 95.5,
        "Contract": "Month-to-month",
    }
    fig = build_3d_universe_figure(
        universe_df,
        optimal_threshold=0.51,
        current_customer=current_customer,
        current_prob=0.82,
        current_risk="High Risk",
    )
    trace_names = [trace.name for trace in fig.data]
    assert "Current Customer (Tab 1)" in trace_names
    current_trace = next(t for t in fig.data if t.name == "Current Customer (Tab 1)")
    assert current_trace.marker.symbol == "diamond"
    assert list(current_trace.x) == [2.0]
    assert list(current_trace.y) == [95.5]
    assert list(current_trace.z) == [0.82]

    bundle = load_3d_universe_bundle(
        pipeline,
        optimal_threshold=0.51,
        data_path=DEFAULT_DATA_PATH,
        sample_size=60,
    )
    assert bundle is not None
    assert len(bundle["clusters"]) == 4
    assert bundle["silhouette_score"] > 0.2
    proj = project_customer_to_universe(
        pipeline,
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 2,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 95.5,
            "TotalCharges": 191.0,
        },
        prob=0.82,
        clustering_artifacts=bundle,
    )
    pca_fig = build_3d_universe_figure(
        bundle["df"],
        optimal_threshold=0.51,
        current_customer={"tenure": 2, "MonthlyCharges": 95.5, "Contract": "Month-to-month"},
        current_prob=0.82,
        current_risk="High Risk",
        projection_mode="pca",
        color_by="cluster",
        show_cluster_hulls=True,
        current_projection=proj,
    )
    pca_trace = next(t for t in pca_fig.data if t.name == "Current Customer (Tab 1)")
    assert list(pca_trace.x) == [proj["pc1"]]
    assert list(pca_trace.y) == [proj["pc2"]]
