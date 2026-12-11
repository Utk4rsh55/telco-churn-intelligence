"""FastAPI backend for the Telco Customer Churn & Retention Intelligence platform."""

from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features import (
    RAW_CATEGORICAL_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    clean_telco_data,
    engineer_features,
    split_features_target,
)
from src.pipeline import load_and_split_data

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path("models/churn_pipeline.joblib")
METRICS_PATH = Path("models/metrics.json")
DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
FEEDBACK_PATH = Path("data/feedback_log.csv")

REQUIRED_FEATURE_COLUMNS = tuple(RAW_NUMERIC_COLUMNS) + tuple(RAW_CATEGORICAL_COLUMNS)
FEEDBACK_COLUMNS = [
    "customer_label",
    "predicted_probability",
    "observed_churned",
    "notes",
    "recorded_at",
]
SHAP_DISCLAIMER = (
    "SHAP attributions indicate statistical associations learned by the model "
    "for this feature set and do not establish causal relationships."
)


class CustomerProfile(BaseModel):
    """Input schema for a single Telco customer profile."""

    model_config = ConfigDict(extra="ignore")

    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: float = Field(default=12.0, ge=0.0, le=120.0)
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "No"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(default=75.0, ge=0.0, le=500.0)
    TotalCharges: float = Field(default=900.0, ge=0.0, le=50000.0)


class SimulateRequest(BaseModel):
    """Request schema for baseline vs. modified What-If simulation."""

    baseline: CustomerProfile
    modified: dict[str, Any]


class FeedbackCreateRequest(BaseModel):
    """Request schema for recording observed post-prediction churn outcomes."""

    customer_label: str = Field(..., min_length=1, max_length=120)
    predicted_probability: float = Field(..., ge=0.0, le=1.0)
    observed_churned: bool
    notes: str = Field(default="", max_length=500)
    recorded_at: str | None = None


class AppState:
    """In-memory artifacts loaded at FastAPI startup."""

    def __init__(self) -> None:
        self.pipeline: Any = None
        self.metrics: dict[str, Any] = {}
        self.raw_df: pd.DataFrame = pd.DataFrame()
        self.X_test: pd.DataFrame = pd.DataFrame()
        self.y_test: pd.Series = pd.Series(dtype=int)
        self.test_probs: np.ndarray = np.array([], dtype=float)
        self.feature_names: list[str] = []
        self.explainer: Any = None
        self.explainer_type: str = ""
        self.tenure_bounds: tuple[float, float] = (0.0, 72.0)
        self.monthly_bounds: tuple[float, float] = (18.0, 120.0)


state = AppState()


def _resolve_path(rel_path: Path) -> Path:
    return rel_path if rel_path.is_absolute() else BASE_DIR / rel_path


def _classify_risk_tier(prob: float, threshold: float) -> Literal["Low", "Medium", "High"]:
    medium_cutoff = max(0.30, threshold * 0.65)
    if prob >= threshold:
        return "High"
    if prob >= medium_cutoff:
        return "Medium"
    return "Low"


def _humanize_feature_name(raw_name: str) -> str:
    """Format transformed ColumnTransformer feature names cleanly for display."""
    mapping = {
        "avg_monthly_spend": "Average Monthly Spend",
        "charge_delta": "Monthly vs. Historical Charge Delta",
        "addon_service_count": "Active Add-on Service Count",
        "is_auto_pay": "Automatic Payment Enrollment",
        "tenure": "Customer Tenure (Months)",
        "MonthlyCharges": "Monthly Charges",
        "TotalCharges": "Total Charges",
        "SeniorCitizen": "Senior Citizen Indicator",
    }
    if raw_name in mapping:
        return mapping[raw_name]
    if "_" in raw_name:
        col, val = raw_name.split("_", 1)
        return f"{col}: {val}"
    return raw_name


def _driver_to_sentence(feature_name: str, shap_value: float) -> str:
    label = _humanize_feature_name(feature_name)
    direction = "increases" if shap_value >= 0 else "reduces"
    magnitude = abs(shap_value)
    strength = "strongly" if magnitude >= 0.35 else "moderately" if magnitude >= 0.12 else "slightly"
    return f"{label} {strength} {direction} predicted churn risk (SHAP {shap_value:+.3f})."


def _build_auditable_recommendations(
    customer: dict[str, Any],
    prob: float,
    threshold: float,
) -> tuple[str, list[dict[str, str]]]:
    """Generate deterministic, auditable retention actions without demographic gating.

    Note: ``gender`` and ``SeniorCitizen`` are never used to gate or deny retention offers.
    """
    risk_tier = _classify_risk_tier(prob, threshold)
    if risk_tier == "Low":
        return (
            "No retention offer required ($0 spend); maintain standard lifecycle engagement.",
            [
                {
                    "rule": "low_risk_baseline",
                    "reason": (
                        f"Predicted churn probability ({prob:.1%}) is below the medium-risk "
                        f"monitoring cutoff ({max(0.30, threshold * 0.65):.1%})."
                    ),
                    "action": "Continue regular service communications without deploying a $15 offer.",
                }
            ],
        )

    rules: list[dict[str, str]] = []
    contract = str(customer.get("Contract", ""))
    payment = str(customer.get("PaymentMethod", ""))
    internet = str(customer.get("InternetService", ""))
    tech_support = str(customer.get("TechSupport", ""))
    online_security = str(customer.get("OnlineSecurity", ""))
    tenure = float(customer.get("tenure", 0.0))

    if contract == "Month-to-month":
        rules.append(
            {
                "rule": "month_to_month_contract_upgrade",
                "reason": "Customer is on a flexible Month-to-month contract with elevated churn exposure.",
                "action": "Offer a $15 loyalty credit conditional on migrating to a 1-year contract.",
            }
        )

    if payment == "Electronic check":
        rules.append(
            {
                "rule": "electronic_check_autopay_migration",
                "reason": "Manual Electronic check billing correlates with higher churn risk.",
                "action": "Offer a one-time $15 billing credit for enrolling in automatic payments.",
            }
        )

    if internet == "Fiber optic" and (tech_support == "No" or online_security == "No"):
        rules.append(
            {
                "rule": "fiber_protection_bundle",
                "reason": "Fiber optic subscriber lacks Tech Support and/or Online Security add-ons.",
                "action": "Provide a discounted Tech Support + Online Security trial bundle.",
            }
        )

    if tenure <= 6.0:
        rules.append(
            {
                "rule": "early_tenure_onboarding",
                "reason": f"Customer tenure is {int(tenure)} months (early lifecycle window <= 6 months).",
                "action": "Schedule proactive onboarding check-in and billing clarity review.",
            }
        )

    if not rules:
        rules.append(
            {
                "rule": "general_at_risk_retention",
                "reason": f"Predicted churn probability ({prob:.1%}) meets or exceeds intervention threshold.",
                "action": "Deploy targeted $15 retention credit and proactive account review.",
            }
        )

    summary = " | ".join(r["action"] for r in rules)
    return summary, rules


def _compute_shap_matrix(input_df: pd.DataFrame) -> np.ndarray:
    features_step = state.pipeline.named_steps["features"]
    preprocessor = state.pipeline.named_steps["preprocessor"]
    transformed = np.asarray(preprocessor.transform(features_step.transform(input_df)), dtype=float)

    if state.explainer_type == "LinearExplainer":
        explanation = state.explainer(transformed)
        return np.asarray(explanation.values, dtype=float)

    raw_vals = state.explainer.shap_values(transformed)
    if isinstance(raw_vals, list):
        return np.asarray(raw_vals[1], dtype=float)
    arr = np.asarray(raw_vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _extract_top_drivers(shap_row: np.ndarray, top_n: int = 8) -> list[dict[str, Any]]:
    indices = np.argsort(np.abs(shap_row))[::-1][:top_n]
    drivers: list[dict[str, Any]] = []
    for idx in indices:
        fname = state.feature_names[int(idx)]
        val = float(shap_row[int(idx)])
        drivers.append(
            {
                "feature": fname,
                "label": _humanize_feature_name(fname),
                "shap_value": round(val, 4),
                "direction": "increases_churn" if val >= 0 else "reduces_churn",
                "summary": _driver_to_sentence(fname, val),
            }
        )
    return drivers


def _normalize_to_range(values: np.ndarray, low: float, high: float, out_min: float, out_max: float) -> np.ndarray:
    span = high - low
    if span <= 0:
        return np.full_like(values, (out_min + out_max) / 2.0, dtype=float)
    clipped = np.clip((values - low) / span, 0.0, 1.0)
    return out_min + clipped * (out_max - out_min)


def _read_feedback_rows() -> list[dict[str, Any]]:
    feedback_file = _resolve_path(FEEDBACK_PATH)
    if not feedback_file.exists():
        return []
    rows: list[dict[str, Any]] = []
    with feedback_file.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "customer_label": row.get("customer_label", ""),
                    "predicted_probability": float(row.get("predicted_probability", 0.0)),
                    "observed_churned": str(row.get("observed_churned", "")).lower() == "true",
                    "notes": row.get("notes", ""),
                    "recorded_at": row.get("recorded_at", ""),
                }
            )
    rows.reverse()
    return rows


def _compute_segment_metrics(threshold: float) -> dict[str, list[dict[str, Any]]]:
    if state.X_test.empty or len(state.test_probs) == 0:
        return {"Contract": [], "SeniorCitizen": []}

    eval_df = state.X_test.copy()
    eval_df["y_true"] = state.y_test.to_numpy()
    eval_df["y_prob"] = state.test_probs
    eval_df["y_pred"] = (state.test_probs >= threshold).astype(int)

    segments: dict[str, list[dict[str, Any]]] = {}
    for col in ("Contract", "SeniorCitizen"):
        group_rows: list[dict[str, Any]] = []
        for val, grp in eval_df.groupby(col, sort=True):
            y_t = grp["y_true"].to_numpy()
            y_p = grp["y_pred"].to_numpy()
            y_prob = grp["y_prob"].to_numpy()
            tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
            roc = float(roc_auc_score(y_t, y_prob)) if len(np.unique(y_t)) > 1 else None
            fpr = float(fp / max(fp + tn, 1))
            fnr = float(fn / max(fn + tp, 1))
            label = (
                "Senior Citizen (1)" if col == "SeniorCitizen" and int(val) == 1
                else "Non-Senior (0)" if col == "SeniorCitizen"
                else str(val)
            )
            group_rows.append(
                {
                    "segment": label,
                    "raw_value": str(val),
                    "count": int(len(grp)),
                    "actual_churn_rate": round(float(y_t.mean()), 4),
                    "predicted_churn_rate": round(float(y_p.mean()), 4),
                    "roc_auc": round(roc, 4) if roc is not None else None,
                    "precision": round(float(precision_score(y_t, y_p, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 4),
                    "f1": round(float(f1_score(y_t, y_p, zero_division=0)), 4),
                    "false_positive_rate": round(fpr, 4),
                    "false_negative_rate": round(fnr, 4),
                }
            )
        segments[col] = group_rows
    return segments


def _initialize_state() -> None:
    model_file = _resolve_path(MODEL_PATH)
    metrics_file = _resolve_path(METRICS_PATH)
    data_file = _resolve_path(DATA_PATH)

    if not model_file.exists():
        raise FileNotFoundError(f"Trained pipeline not found at {model_file}")
    if not metrics_file.exists():
        raise FileNotFoundError(f"Metrics artifact not found at {metrics_file}")

    state.pipeline = joblib.load(model_file)
    state.metrics = json.loads(metrics_file.read_text(encoding="utf-8"))

    if data_file.exists():
        state.raw_df = pd.read_csv(data_file)
        cleaned = clean_telco_data(state.raw_df)
        state.tenure_bounds = (
            float(cleaned["tenure"].min()),
            float(cleaned["tenure"].max()),
        )
        state.monthly_bounds = (
            float(cleaned["MonthlyCharges"].min()),
            float(cleaned["MonthlyCharges"].max()),
        )
        X_train, X_test, _, y_test = load_and_split_data(data_path=data_file)
        state.X_test = X_test
        state.y_test = y_test
        state.test_probs = state.pipeline.predict_proba(X_test)[:, 1]
    else:
        X_train = pd.DataFrame([CustomerProfile().model_dump()])

    features_step = state.pipeline.named_steps["features"]
    preprocessor = state.pipeline.named_steps["preprocessor"]
    classifier = state.pipeline.named_steps["classifier"]
    state.feature_names = [str(n) for n in preprocessor.get_feature_names_out()]

    bg_sample = X_train.iloc[:100]
    bg_transformed = np.asarray(
        preprocessor.transform(features_step.transform(bg_sample)),
        dtype=float,
    )

    if hasattr(classifier, "coef_"):
        state.explainer_type = "LinearExplainer"
        state.explainer = shap.LinearExplainer(
            classifier,
            bg_transformed,
            feature_names=state.feature_names,
        )
    else:
        state.explainer_type = "TreeExplainer"
        state.explainer = shap.TreeExplainer(classifier)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _initialize_state()
    yield


app = FastAPI(
    title="Telco Customer Churn & Retention Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service health, loaded estimator name, optimal threshold, and counts."""
    if state.pipeline is None:
        raise HTTPException(status_code=503, detail="Model pipeline not initialized.")

    estimator_name = type(state.pipeline.named_steps["classifier"]).__name__
    optimal_threshold = float(state.metrics.get("optimal_threshold", 0.51))
    feedback_rows = _read_feedback_rows()

    return {
        "status": "ok",
        "estimator_name": estimator_name,
        "explainer_type": state.explainer_type,
        "optimal_threshold": optimal_threshold,
        "dataset_row_count": int(len(state.raw_df)),
        "feedback_count": len(feedback_rows),
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    """Return CV/test metrics JSON plus held-out test segment parity diagnostics."""
    if not state.metrics:
        raise HTTPException(status_code=503, detail="Metrics not loaded.")

    optimal_threshold = float(state.metrics["optimal_threshold"])
    selected_model = state.metrics["selected_model"]
    opt_test = state.metrics["test_results"][selected_model]["at_optimal_threshold"]
    missed_cost_unit = float(state.metrics["cost_matrix"]["missed_churner_cost"])
    offer_cost_unit = float(state.metrics["cost_matrix"]["retention_offer_cost"])

    tp = int(opt_test["tp"])
    fp = int(opt_test["fp"])
    fn = int(opt_test["fn"])
    no_intervention_cost = round(missed_cost_unit * (tp + fn), 2)
    test_total_cost = float(opt_test["total_cost"])
    offer_spend = round(offer_cost_unit * (tp + fp), 2)
    missed_churn_loss = round(missed_cost_unit * fn, 2)
    net_benefit = round(no_intervention_cost - test_total_cost, 2)

    return {
        **state.metrics,
        "cost_summary": {
            "no_intervention_cost": no_intervention_cost,
            "test_total_cost": test_total_cost,
            "net_benefit": net_benefit,
            "offer_spend": offer_spend,
            "missed_churn_loss": missed_churn_loss,
        },
        "segment_evaluation": _compute_segment_metrics(optimal_threshold),
    }


@app.get("/api/customers/universe")
def get_customer_universe(limit: int = Query(default=250, ge=1, le=2000)) -> dict[str, Any]:
    """Sample deterministic customer points with predictions, top SHAP drivers, and 3D coordinates."""
    if state.raw_df.empty:
        raise HTTPException(status_code=404, detail="Telco dataset not found.")

    n_sample = min(limit, len(state.raw_df))
    sampled = state.raw_df.sample(n=n_sample, random_state=42).reset_index(drop=True)
    cleaned = clean_telco_data(sampled)
    features_only, _ = split_features_target(sampled)

    probs = state.pipeline.predict_proba(features_only)[:, 1]
    shap_matrix = _compute_shap_matrix(features_only)
    optimal_threshold = float(state.metrics["optimal_threshold"])

    x_coords = _normalize_to_range(
        cleaned["tenure"].to_numpy(dtype=float),
        state.tenure_bounds[0],
        state.tenure_bounds[1],
        -4.0,
        4.0,
    )
    y_coords = np.clip(probs, 0.0, 1.0) * 4.5
    z_coords = _normalize_to_range(
        cleaned["MonthlyCharges"].to_numpy(dtype=float),
        state.monthly_bounds[0],
        state.monthly_bounds[1],
        -4.0,
        4.0,
    )

    customers: list[dict[str, Any]] = []
    for idx in range(n_sample):
        row = sampled.iloc[idx]
        prob = float(probs[idx])
        tier = _classify_risk_tier(prob, optimal_threshold)
        action, _ = _build_auditable_recommendations(row.to_dict(), prob, optimal_threshold)
        top_drivers = _extract_top_drivers(shap_matrix[idx], top_n=3)
        customers.append(
            {
                "customerID": str(row.get("customerID", f"ROW-{idx}")),
                "tenure": int(cleaned.loc[idx, "tenure"]),
                "MonthlyCharges": round(float(cleaned.loc[idx, "MonthlyCharges"]), 2),
                "TotalCharges": round(float(cleaned.loc[idx, "TotalCharges"]), 2),
                "Contract": str(row["Contract"]),
                "InternetService": str(row["InternetService"]),
                "PaymentMethod": str(row["PaymentMethod"]),
                "SeniorCitizen": int(cleaned.loc[idx, "SeniorCitizen"]),
                "actual_churn": str(row.get("Churn", "")),
                "churn_probability": round(prob, 4),
                "risk_tier": tier,
                "recommended_action": action,
                "top_drivers": top_drivers,
                "coords": {
                    "x": round(float(x_coords[idx]), 4),
                    "y": round(float(y_coords[idx]), 4),
                    "z": round(float(z_coords[idx]), 4),
                },
            }
        )

    return {
        "count": len(customers),
        "optimal_threshold": optimal_threshold,
        "axes": {
            "x": "Tenure (months, normalized -4 to +4)",
            "y": "Predicted Churn Probability (0 to 4.5)",
            "z": "Monthly Charges ($, normalized -4 to +4)",
        },
        "customers": customers,
    }


@app.post("/api/predict")
def predict_single(profile: CustomerProfile) -> dict[str, Any]:
    """Score a single customer profile, compute SHAP drivers, and return auditable actions."""
    record = profile.model_dump()
    input_df = pd.DataFrame([record])

    prob = float(state.pipeline.predict_proba(input_df)[0, 1])
    optimal_threshold = float(state.metrics["optimal_threshold"])
    risk_tier = _classify_risk_tier(prob, optimal_threshold)
    engineered_row = engineer_features(input_df).iloc[0]

    shap_row = _compute_shap_matrix(input_df)[0]
    drivers = _extract_top_drivers(shap_row, top_n=10)
    positive_drivers = [d for d in drivers if d["shap_value"] > 0][:3]
    negative_drivers = [d for d in drivers if d["shap_value"] < 0][:3]

    recommendation_summary, recommendation_rules = _build_auditable_recommendations(
        record, prob, optimal_threshold
    )

    return {
        "churn_probability": round(prob, 4),
        "churn_predicted": prob >= optimal_threshold,
        "optimal_threshold": optimal_threshold,
        "risk_tier": risk_tier,
        "explainer_type": state.explainer_type,
        "shap_disclaimer": SHAP_DISCLAIMER,
        "engineered_features": {
            "avg_monthly_spend": round(float(engineered_row["avg_monthly_spend"]), 2),
            "charge_delta": round(float(engineered_row["charge_delta"]), 2),
            "addon_service_count": int(engineered_row["addon_service_count"]),
            "is_auto_pay": int(engineered_row["is_auto_pay"]),
        },
        "drivers": drivers,
        "plain_english_summary": {
            "risk_increasing": [d["summary"] for d in positive_drivers],
            "risk_reducing": [d["summary"] for d in negative_drivers],
        },
        "recommended_action": recommendation_summary,
        "recommendation_rules": recommendation_rules,
    }


@app.post("/api/simulate")
def simulate_what_if(payload: SimulateRequest) -> dict[str, Any]:
    """Compare baseline vs. modified customer profiles through the live pipeline."""
    baseline_dict = payload.baseline.model_dump()
    merged_dict = {**baseline_dict, **payload.modified}
    modified_profile = CustomerProfile(**merged_dict)
    modified_dict = modified_profile.model_dump()

    df_pair = pd.DataFrame([baseline_dict, modified_dict])
    probs = state.pipeline.predict_proba(df_pair)[:, 1]

    baseline_prob = float(probs[0])
    simulated_prob = float(probs[1])
    delta = simulated_prob - baseline_prob
    optimal_threshold = float(state.metrics["optimal_threshold"])

    baseline_tier = _classify_risk_tier(baseline_prob, optimal_threshold)
    simulated_tier = _classify_risk_tier(simulated_prob, optimal_threshold)

    modified_fields = [
        {
            "field": key,
            "baseline_value": baseline_dict[key],
            "simulated_value": modified_dict[key],
        }
        for key in baseline_dict
        if baseline_dict[key] != modified_dict[key]
    ]

    return {
        "baseline_probability": round(baseline_prob, 4),
        "simulated_probability": round(simulated_prob, 4),
        "probability_delta": round(delta, 4),
        "baseline_risk_tier": baseline_tier,
        "simulated_risk_tier": simulated_tier,
        "risk_tier_changed": baseline_tier != simulated_tier,
        "optimal_threshold": optimal_threshold,
        "modified_fields": modified_fields,
    }


@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate an uploaded CSV file, score all rows, and return summary + scored records."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Uploaded file must have a .csv extension.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        df_raw = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV file: {exc}") from exc

    if df_raw.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains zero data rows.")

    missing_cols = [col for col in REQUIRED_FEATURE_COLUMNS if col not in df_raw.columns]
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required Telco columns: {', '.join(missing_cols)}",
        )

    feature_df = df_raw.drop(columns=["Churn"], errors="ignore")
    try:
        cleaned = clean_telco_data(feature_df)
        probs = state.pipeline.predict_proba(feature_df)[:, 1]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to score CSV rows: {exc}") from exc

    optimal_threshold = float(state.metrics["optimal_threshold"])
    high_count = 0
    medium_count = 0
    low_count = 0
    revenue_at_risk = 0.0
    scored_rows: list[dict[str, Any]] = []

    for idx in range(len(df_raw)):
        row_raw = df_raw.iloc[idx]
        prob = float(probs[idx])
        tier = _classify_risk_tier(prob, optimal_threshold)
        monthly_charge = float(cleaned.loc[idx, "MonthlyCharges"])

        if tier == "High":
            high_count += 1
            revenue_at_risk += monthly_charge
        elif tier == "Medium":
            medium_count += 1
        else:
            low_count += 1

        action, _ = _build_auditable_recommendations(row_raw.to_dict(), prob, optimal_threshold)
        scored_rows.append(
            {
                "customerID": str(row_raw.get("customerID", f"ROW-{idx + 1}")),
                "tenure": int(cleaned.loc[idx, "tenure"]),
                "MonthlyCharges": round(monthly_charge, 2),
                "Contract": str(row_raw["Contract"]),
                "InternetService": str(row_raw["InternetService"]),
                "PaymentMethod": str(row_raw["PaymentMethod"]),
                "churn_probability": round(prob, 4),
                "churn_predicted": prob >= optimal_threshold,
                "risk_tier": tier,
                "recommended_action": action,
            }
        )

    return {
        "total_rows": len(scored_rows),
        "high_risk_count": high_count,
        "medium_risk_count": medium_count,
        "low_risk_count": low_count,
        "estimated_revenue_at_risk": round(revenue_at_risk, 2),
        "optimal_threshold": optimal_threshold,
        "rows": scored_rows,
    }


@app.post("/api/feedback", status_code=201)
def record_feedback(payload: FeedbackCreateRequest) -> dict[str, Any]:
    """Append observed churn outcome feedback to data/feedback_log.csv."""
    feedback_file = _resolve_path(FEEDBACK_PATH)
    feedback_file.parent.mkdir(parents=True, exist_ok=True)
    write_header = not feedback_file.exists() or feedback_file.stat().st_size == 0

    recorded_at = payload.recorded_at or datetime.now(timezone.utc).isoformat()
    entry = {
        "customer_label": payload.customer_label.strip(),
        "predicted_probability": round(float(payload.predicted_probability), 4),
        "observed_churned": bool(payload.observed_churned),
        "notes": payload.notes.strip(),
        "recorded_at": recorded_at,
    }

    with feedback_file.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FEEDBACK_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(entry)

    return {
        "status": "recorded",
        "entry": entry,
        "total_feedback_count": len(_read_feedback_rows()),
    }


@app.get("/api/feedback")
def list_feedback() -> dict[str, Any]:
    """Return recorded post-prediction outcome feedback entries (newest first)."""
    entries = _read_feedback_rows()
    return {
        "count": len(entries),
        "entries": entries,
    }
