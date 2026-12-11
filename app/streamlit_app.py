"""Interactive Streamlit application for Telco Customer Churn prediction & SHAP explainability."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
_cwd = Path.cwd()
if str(_cwd) not in sys.path:
    sys.path.insert(0, str(_cwd))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.features import engineer_features
from src.pipeline import (
    cluster_customer_universe,
    load_and_split_data,
    project_customer_to_universe,
)

MODEL_PATH = Path("models/churn_pipeline.joblib")
METRICS_PATH = Path("models/metrics.json")
DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

RISK_COLORS = {
    "Low Risk": "#15803D",
    "Medium Risk": "#D97706",
    "High Risk": "#DC2626",
}


def _inject_light_theme_css() -> None:
    """Apply clean light card and KPI metric styling without purple gradients."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #1E293B;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F766E;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }
        div[data-testid="stMetricLabel"] {
            color: #475569;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #0F172A;
        }
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px 20px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 16px;
        }
        .header-subtitle {
            color: #475569;
            font-size: 0.95rem;
            margin-top: -6px;
            margin-bottom: 14px;
        }
        div[data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #E2E8F0;
        }
        button[data-baseweb="tab"] {
            background-color: #F1F5F9;
            border-radius: 8px 8px 0 0;
            color: #334155;
            font-weight: 600;
            padding: 8px 16px;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #FFFFFF;
            color: #0F766E;
            border-top: 2px solid #0F766E;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the serialized sklearn Pipeline from relative Path."""
    return joblib.load(model_path)


@st.cache_data
def load_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load training CV and test metrics JSON from relative Path."""
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@st.cache_resource
def load_background_matrix(_pipeline: Any, data_path: Path = DATA_PATH, max_rows: int = 100) -> np.ndarray:
    """Create a transformed background sample for SHAP explainers."""
    features_step = _pipeline.named_steps["features"]
    preprocessor = _pipeline.named_steps["preprocessor"]

    if data_path.exists():
        X_train, _, _, _ = load_and_split_data(data_path=data_path)
        sample = X_train.iloc[:max_rows]
        return np.asarray(preprocessor.transform(features_step.transform(sample)), dtype=float)

    n_features = len(preprocessor.get_feature_names_out())
    return np.zeros((1, n_features), dtype=float)


@st.cache_data
def get_held_out_test_predictions(_pipeline: Any, data_path: Path = DATA_PATH) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (y_test, test_probs) on the held-out 20% split for cost simulation."""
    if not data_path.exists():
        return None
    _, X_test, _, y_test = load_and_split_data(data_path=data_path)
    probs = _pipeline.predict_proba(X_test)[:, 1]
    return y_test.to_numpy(), probs


@st.cache_resource
def load_3d_universe_bundle(
    _pipeline: Any,
    optimal_threshold: float,
    data_path: Path = DATA_PATH,
    sample_size: int = 500,
) -> dict[str, Any] | None:
    """Sample customers from raw CSV and fit PCA + K-Means clusters."""
    if not data_path.exists():
        return None

    raw_df = pd.read_csv(data_path)
    if sample_size < len(raw_df):
        raw_df = raw_df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    return cluster_customer_universe(
        _pipeline,
        raw_df,
        optimal_threshold=optimal_threshold,
        n_clusters=4,
        random_state=42,
    )


@st.cache_data
def load_3d_universe_data(
    _pipeline: Any,
    optimal_threshold: float,
    data_path: Path = DATA_PATH,
    sample_size: int = 500,
) -> pd.DataFrame | None:
    """Sample customers from raw CSV and compute probabilities, tiers, and clusters."""
    bundle = load_3d_universe_bundle(
        _pipeline,
        optimal_threshold=optimal_threshold,
        data_path=data_path,
        sample_size=sample_size,
    )
    return None if bundle is None else bundle["df"]


def build_3d_universe_figure(
    universe_df: pd.DataFrame,
    optimal_threshold: float,
    current_customer: dict[str, Any] | None = None,
    current_prob: float | None = None,
    current_risk: str | None = None,
    projection_mode: str = "business",
    color_by: str = "cluster",
    show_cluster_hulls: bool = True,
    current_projection: dict[str, Any] | None = None,
) -> go.Figure:
    """Build an interactive Plotly 3D scatter plot with clusters, hulls, and Tab 1 customer."""
    fig = go.Figure()

    use_pca = projection_mode == "pca" and {"pc1", "pc2"} <= set(universe_df.columns)
    x_col = "pc1" if use_pca else "tenure"
    y_col = "pc2" if use_pca else "MonthlyCharges"
    x_title = "Behavioral Component 1 (PC1)" if use_pca else "Tenure (Months)"
    y_title = "Behavioral Component 2 (PC2)" if use_pca else "Monthly Charges ($)"

    has_clusters = {"cluster_id", "cluster_label", "cluster_color"} <= set(universe_df.columns)

    # Translucent 3D cluster envelopes + centroids
    if show_cluster_hulls and has_clusters and not universe_df.empty:
        for cid, grp in universe_df.groupby("cluster_id", sort=True):
            label = str(grp["cluster_label"].iloc[0])
            color = str(grp["cluster_color"].iloc[0])
            if len(grp) >= 4:
                fig.add_trace(
                    go.Mesh3d(
                        x=grp[x_col],
                        y=grp[y_col],
                        z=grp["churn_probability"],
                        alphahull=0,
                        opacity=0.09,
                        color=color,
                        name=f"{label} Envelope",
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            cx = float(grp[x_col].mean())
            cy = float(grp[y_col].mean())
            cz = float(grp["churn_probability"].mean())
            fig.add_trace(
                go.Scatter3d(
                    x=[cx],
                    y=[cy],
                    z=[cz],
                    mode="markers+text",
                    text=[f"C{int(cid) + 1}: {label}"],
                    textposition="top center",
                    textfont=dict(size=10, color="#0F172A"),
                    marker=dict(
                        symbol="cross",
                        size=7,
                        color=color,
                        line=dict(color="#0F172A", width=1.5),
                    ),
                    name=f"Centroid: {label}",
                    showlegend=False,
                    hovertemplate=(
                        f"<b>Cluster {int(cid) + 1}: {label}</b><br>"
                        f"Customers: {len(grp)}<br>"
                        f"Avg Tenure: {grp['tenure'].mean():.1f} mo<br>"
                        f"Avg Monthly: ${grp['MonthlyCharges'].mean():.2f}<br>"
                        f"Avg Churn Prob: {cz:.1%}<extra>Cluster Centroid</extra>"
                    ),
                )
            )

    if color_by == "cluster" and has_clusters:
        for _, grp in universe_df.groupby("cluster_id", sort=True):
            label = str(grp["cluster_label"].iloc[0])
            color = str(grp["cluster_color"].iloc[0])
            customdata = np.stack(
                [
                    grp["customerID"],
                    grp["Contract"],
                    grp["PaymentMethod"],
                    grp["risk_tier"],
                    grp["tenure"].round(0).astype(int).astype(str),
                    grp["MonthlyCharges"].round(2).astype(str),
                ],
                axis=-1,
            )
            fig.add_trace(
                go.Scatter3d(
                    x=grp[x_col],
                    y=grp[y_col],
                    z=grp["churn_probability"],
                    mode="markers",
                    name=f"{label} ({len(grp)})",
                    marker=dict(
                        size=4.5,
                        color=color,
                        opacity=0.80,
                        line=dict(width=0.4, color="#FFFFFF"),
                    ),
                    customdata=customdata,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Cluster: " + label + "<br>"
                        "Risk Tier: %{customdata[3]}<br>"
                        "Tenure: %{customdata[4]} mo · Monthly: $%{customdata[5]}<br>"
                        "Churn Probability: %{z:.1%}<br>"
                        "Contract: %{customdata[1]}<br>"
                        "Payment: %{customdata[2]}<extra></extra>"
                    ),
                )
            )
    else:
        for tier in ("Low Risk", "Medium Risk", "High Risk"):
            subset = universe_df[universe_df["risk_tier"] == tier]
            if subset.empty:
                continue
            customdata = np.stack(
                [
                    subset["customerID"],
                    subset["Contract"],
                    subset["PaymentMethod"],
                    subset["Churn"],
                ],
                axis=-1,
            )
            fig.add_trace(
                go.Scatter3d(
                    x=subset[x_col],
                    y=subset[y_col],
                    z=subset["churn_probability"],
                    mode="markers",
                    name=f"{tier} ({len(subset)})",
                    marker=dict(
                        size=4.5,
                        color=RISK_COLORS[tier],
                        opacity=0.76,
                        line=dict(width=0.4, color="#FFFFFF"),
                    ),
                    customdata=customdata,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        f"{x_title}: %{{x:.2f}}<br>"
                        f"{y_title}: %{{y:.2f}}<br>"
                        "Churn Probability: %{z:.1%}<br>"
                        "Contract: %{customdata[1]}<br>"
                        "Payment: %{customdata[2]}<br>"
                        "Actual Churn: %{customdata[3]}<extra>" + tier + "</extra>"
                    ),
                )
            )

    # Cost-optimal threshold decision plane at Z = optimal_threshold
    x_min = float(universe_df[x_col].min()) if not universe_df.empty else 0.0
    x_max = float(universe_df[x_col].max()) if not universe_df.empty else 72.0
    y_min = float(universe_df[y_col].min()) if not universe_df.empty else 18.0
    y_max = float(universe_df[y_col].max()) if not universe_df.empty else 120.0

    fig.add_trace(
        go.Surface(
            x=[x_min, x_max],
            y=[y_min, y_max],
            z=[[optimal_threshold, optimal_threshold], [optimal_threshold, optimal_threshold]],
            showscale=False,
            opacity=0.14,
            colorscale=[[0, "#0F766E"], [1, "#0F766E"]],
            name=f"Threshold ({optimal_threshold:.2f})",
            hoverinfo="skip",
        )
    )

    if current_customer is not None and current_prob is not None:
        curr_x = (
            float(current_projection["pc1"])
            if use_pca and current_projection is not None
            else float(current_customer["tenure"])
        )
        curr_y = (
            float(current_projection["pc2"])
            if use_pca and current_projection is not None
            else float(current_customer["MonthlyCharges"])
        )
        cluster_desc = (
            f"<br>Assigned Cluster: {current_projection['cluster_label']}"
            if current_projection is not None
            else ""
        )
        fig.add_trace(
            go.Scatter3d(
                x=[curr_x],
                y=[curr_y],
                z=[float(current_prob)],
                mode="markers+text",
                name="Current Customer (Tab 1)",
                text=["Current Customer"],
                textposition="top center",
                marker=dict(
                    symbol="diamond",
                    size=10,
                    color="#0284C7",
                    opacity=1.0,
                    line=dict(color="#0F172A", width=2),
                ),
                hovertemplate=(
                    "<b>Current Tab 1 Customer</b><br>"
                    f"Tenure: {float(current_customer['tenure']):.0f} months<br>"
                    f"Monthly Charges: ${float(current_customer['MonthlyCharges']):.2f}<br>"
                    "Churn Probability: %{z:.1%}<br>"
                    f"Risk Tier: {current_risk or 'N/A'}"
                    f"{cluster_desc}<br>"
                    f"Contract: {current_customer.get('Contract', '')}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        height=640,
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor="#F8FAFC",
        font=dict(color="#1E293B"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor="#E2E8F0",
            borderwidth=1,
        ),
        scene=dict(
            bgcolor="#FFFFFF",
            xaxis=dict(
                title=x_title,
                backgroundcolor="#F8FAFC",
                gridcolor="#E2E8F0",
                zerolinecolor="#CBD5E1",
            ),
            yaxis=dict(
                title=y_title,
                backgroundcolor="#F8FAFC",
                gridcolor="#E2E8F0",
                zerolinecolor="#CBD5E1",
            ),
            zaxis=dict(
                title="Predicted Churn Probability",
                range=[0.0, 1.0],
                tickformat=".0%",
                backgroundcolor="#F8FAFC",
                gridcolor="#E2E8F0",
                zerolinecolor="#CBD5E1",
            ),
            camera=dict(eye=dict(x=1.55, y=1.45, z=1.1)),
        ),
    )
    return fig


def compute_shap_drivers(
    pipeline: Any,
    input_df: pd.DataFrame,
    background_transformed: np.ndarray | None = None,
    top_n: int = 12,
) -> pd.DataFrame:
    """Compute per-feature SHAP contributions for a single customer row.

    Uses ``shap.LinearExplainer`` for linear classifiers (e.g., LogisticRegression)
    and ``shap.TreeExplainer`` when a tree-based model is saved.
    """
    features_step = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    engineered = features_step.transform(input_df)
    transformed = np.asarray(preprocessor.transform(engineered), dtype=float)
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    if hasattr(classifier, "coef_"):
        bg = (
            background_transformed
            if background_transformed is not None
            else np.zeros((1, transformed.shape[1]), dtype=float)
        )
        explainer = shap.LinearExplainer(classifier, bg, feature_names=feature_names)
        explanation = explainer(transformed)
        shap_vals = np.asarray(explanation.values[0], dtype=float)
    else:
        explainer = shap.TreeExplainer(classifier)
        raw_vals = explainer.shap_values(transformed)
        if isinstance(raw_vals, list):
            shap_vals = np.asarray(raw_vals[1][0], dtype=float)
        else:
            arr = np.asarray(raw_vals, dtype=float)
            if arr.ndim == 3:
                shap_vals = arr[0, :, 1]
            else:
                shap_vals = arr[0]

    drivers = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": shap_vals,
            "abs_shap": np.abs(shap_vals),
            "effect": np.where(
                shap_vals >= 0,
                "Increases Churn Risk",
                "Reduces Churn Risk",
            ),
        }
    )
    return drivers.sort_values("abs_shap", ascending=False).head(top_n).reset_index(drop=True)


def classify_risk_and_action(
    prob: float,
    threshold: float,
    customer: pd.Series | dict[str, Any],
) -> tuple[str, str]:
    """Return (risk_level, concrete_retention_action) for a customer."""
    medium_cutoff = max(0.30, threshold * 0.65)
    if prob >= threshold:
        risk_level = "High Risk"
    elif prob >= medium_cutoff:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    contract = str(customer.get("Contract", ""))
    payment = str(customer.get("PaymentMethod", ""))
    internet = str(customer.get("InternetService", ""))
    tech_support = str(customer.get("TechSupport", ""))
    online_sec = str(customer.get("OnlineSecurity", ""))
    tenure = float(customer.get("tenure", 0))

    if risk_level == "Low Risk":
        return (
            risk_level,
            "No retention offer needed ($0 spend). Maintain standard lifecycle check-ins.",
        )

    actions: list[str] = []
    if contract == "Month-to-month":
        actions.append("Offer $15 retention credit to migrate to a 1-year contract")
    if "Electronic check" in payment:
        actions.append("incentivize Auto-Pay enrollment (bank transfer/card)")
    if internet == "Fiber optic" and (tech_support == "No" or online_sec == "No"):
        actions.append("bundle discounted Tech Support / Online Security")
    if tenure <= 6:
        actions.append("trigger early-tenure onboarding concierge outreach")

    if not actions:
        actions.append("Deploy $15 targeted retention credit and proactive account review")

    prefix = "Immediate Action: " if risk_level == "High Risk" else "Watchlist Action: "
    return risk_level, prefix + "; ".join(actions) + "."


def _plot_shap_drivers(drivers_df: pd.DataFrame) -> plt.Figure:
    """Create a horizontal bar chart of top SHAP feature contributions."""
    ordered = drivers_df.sort_values("shap_value", ascending=True)
    colors = ["#DC2626" if v >= 0 else "#15803D" for v in ordered["shap_value"]]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.barh(ordered["feature"], ordered["shap_value"], color=colors)
    ax.axvline(0.0, color="#334155", linewidth=0.9, linestyle="--")
    ax.set_xlabel("SHAP Contribution (Log-Odds Impact on Churn)", color="#334155")
    ax.set_title("Top Customer Churn Drivers", color="#0F172A")
    ax.tick_params(colors="#334155")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def _render_single_customer_tab(
    pipeline: Any,
    optimal_threshold: float,
) -> tuple[dict[str, Any], float, str]:
    st.subheader("Single Customer Churn Risk & SHAP Drivers")

    preset = st.selectbox(
        "Load Preset Customer Profile",
        [
            "High-Risk Month-to-Month Fiber",
            "Medium-Risk New DSL Customer",
            "Low-Risk Two-Year Auto-Pay",
        ],
    )

    if preset == "High-Risk Month-to-Month Fiber":
        defaults = {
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
            "MonthlyCharges": 95.50,
            "TotalCharges": 191.00,
        }
    elif preset == "Medium-Risk New DSL Customer":
        defaults = {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 52.00,
            "TotalCharges": 600.00,
        }
    else:
        defaults = {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 54,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 68.00,
            "TotalCharges": 3672.00,
        }

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Customer & Account**")
            gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(defaults["gender"]))
            senior = st.selectbox("Senior Citizen", [0, 1], index=defaults["SeniorCitizen"], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["No", "Yes"], index=["No", "Yes"].index(defaults["Partner"]))
            dependents = st.selectbox("Dependents", ["No", "Yes"], index=["No", "Yes"].index(defaults["Dependents"]))
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=int(defaults["tenure"]))
            contract_opts = ["Month-to-month", "One year", "Two year"]
            contract = st.selectbox("Contract", contract_opts, index=contract_opts.index(defaults["Contract"]))

        with col2:
            st.markdown("**Phone & Internet Services**")
            phone = st.selectbox("Phone Service", ["No", "Yes"], index=["No", "Yes"].index(defaults["PhoneService"]))
            multi_opts = ["No", "Yes", "No phone service"]
            multiple_lines = st.selectbox("Multiple Lines", multi_opts, index=multi_opts.index(defaults["MultipleLines"]))
            net_opts = ["DSL", "Fiber optic", "No"]
            internet = st.selectbox("Internet Service", net_opts, index=net_opts.index(defaults["InternetService"]))
            addon_opts = ["No", "Yes", "No internet service"]
            online_security = st.selectbox("Online Security", addon_opts, index=addon_opts.index(defaults["OnlineSecurity"]))
            online_backup = st.selectbox("Online Backup", addon_opts, index=addon_opts.index(defaults["OnlineBackup"]))
            device_protection = st.selectbox("Device Protection", addon_opts, index=addon_opts.index(defaults["DeviceProtection"]))

        with col3:
            st.markdown("**Support, Streaming & Billing**")
            tech_support = st.selectbox("Tech Support", addon_opts, index=addon_opts.index(defaults["TechSupport"]))
            streaming_tv = st.selectbox("Streaming TV", addon_opts, index=addon_opts.index(defaults["StreamingTV"]))
            streaming_movies = st.selectbox("Streaming Movies", addon_opts, index=addon_opts.index(defaults["StreamingMovies"]))
            paperless = st.selectbox("Paperless Billing", ["No", "Yes"], index=["No", "Yes"].index(defaults["PaperlessBilling"]))
            pay_opts = [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
            payment_method = st.selectbox("Payment Method", pay_opts, index=pay_opts.index(defaults["PaymentMethod"]))
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=float(defaults["MonthlyCharges"]), step=1.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=15000.0, value=float(defaults["TotalCharges"]), step=10.0)

    customer_record = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    input_df = pd.DataFrame([customer_record])

    prob = float(pipeline.predict_proba(input_df)[0, 1])
    risk_level, action = classify_risk_and_action(prob, optimal_threshold, customer_record)
    engineered = engineer_features(input_df).iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Churn Probability", f"{prob:.1%}")
    m2.metric("Risk Level", risk_level)
    m3.metric("Optimal Threshold", f"{optimal_threshold:.2f}")
    m4.metric("Offer Decision", "Send $15 Offer" if prob >= optimal_threshold else "No Offer")

    if risk_level == "High Risk":
        st.error(f"**Recommended Retention Action:** {action}")
    elif risk_level == "Medium Risk":
        st.warning(f"**Recommended Retention Action:** {action}")
    else:
        st.success(f"**Recommended Retention Action:** {action}")

    with st.expander("Engineered Customer Features", expanded=False):
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("avg_monthly_spend", f"${engineered['avg_monthly_spend']:.2f}")
        e2.metric("charge_delta", f"${engineered['charge_delta']:+.2f}")
        e3.metric("addon_service_count", f"{int(engineered['addon_service_count'])} / 6")
        e4.metric("is_auto_pay", "Yes (1)" if engineered["is_auto_pay"] == 1 else "No (0)")

    bg = load_background_matrix(pipeline)
    drivers_df = compute_shap_drivers(pipeline, input_df, background_transformed=bg, top_n=12)

    clf_name = type(pipeline.named_steps["classifier"]).__name__
    explainer_name = "LinearExplainer" if hasattr(pipeline.named_steps["classifier"], "coef_") else "TreeExplainer"
    with st.container(border=True):
        st.markdown(f"**SHAP Feature Contributions** (`{explainer_name}` for `{clf_name}`)")
        chart_col, table_col = st.columns([3, 2])
        with chart_col:
            fig = _plot_shap_drivers(drivers_df)
            st.pyplot(fig)
            plt.close(fig)
        with table_col:
            display_drivers = drivers_df[["feature", "shap_value", "effect"]].copy()
            display_drivers["shap_value"] = display_drivers["shap_value"].round(4)
            st.dataframe(display_drivers, width="stretch", hide_index=True)

    return customer_record, prob, risk_level


def _render_batch_csv_tab(pipeline: Any, optimal_threshold: float) -> None:
    st.subheader("Batch CSV Upload & Downloadable Predictions")
    st.write(
        "Upload a Telco customer CSV with the standard input columns "
        "(optional `customerID` is preserved; `Churn` is ignored if present)."
    )

    with st.container(border=True):
        uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
        use_sample = False
        if uploaded is None and DATA_PATH.exists():
            use_sample = st.checkbox("Preview using 50 sample rows from data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

        batch_threshold = st.slider(
            "Batch Churn Flag Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(optimal_threshold),
            step=0.01,
            key="batch_threshold",
        )

    df_raw: pd.DataFrame | None = None
    if uploaded is not None:
        df_raw = pd.read_csv(uploaded)
    elif use_sample:
        df_raw = pd.read_csv(DATA_PATH).head(50)

    if df_raw is None:
        st.info("Upload a CSV file above or enable the sample preview to score customers.")
        return

    feature_df = df_raw.drop(columns=["Churn"], errors="ignore")
    try:
        probs = pipeline.predict_proba(feature_df)[:, 1]
    except Exception as exc:
        st.error(f"Could not score uploaded CSV. Verify required columns are present. Error: {exc}")
        return

    preds = (probs >= batch_threshold).astype(int)
    results = df_raw.copy()
    results["churn_probability"] = np.round(probs, 4)
    results["churn_prediction"] = np.where(preds == 1, "Yes", "No")

    risk_levels: list[str] = []
    actions: list[str] = []
    for idx, row in feature_df.iterrows():
        prob_val = float(results.loc[idx, "churn_probability"])
        rl, act = classify_risk_and_action(prob_val, batch_threshold, row)
        risk_levels.append(rl)
        actions.append(act)

    results["risk_level"] = risk_levels
    results["recommended_action"] = actions

    flagged = int(preds.sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers Scored", f"{len(results):,}")
    c2.metric("Flagged At-Risk", f"{flagged:,} ({flagged / max(len(results), 1):.1%})")
    c3.metric("Avg Churn Probability", f"{probs.mean():.1%}")
    c4.metric("Estimated Offer Budget (@ $15)", f"${flagged * 15:,.2f}")

    with st.container(border=True):
        st.dataframe(
            results.sort_values("churn_probability", ascending=False).head(100),
            width="stretch",
            hide_index=True,
        )

    csv_bytes = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Predictions CSV",
        data=csv_bytes,
        file_name="churn_predictions.csv",
        mime="text/csv",
    )


def _render_metrics_simulator_tab(
    pipeline: Any,
    metrics: dict[str, Any],
) -> None:
    st.subheader("Model Metrics & Interactive Business Cost Threshold Simulator")

    st.markdown(
        f"<div class='section-card'>"
        f"<strong>Selected Production Model:</strong> <code>{metrics['selected_model']}</code> &nbsp;|&nbsp; "
        f"<strong>Optimal Threshold:</strong> <code>{metrics['optimal_threshold']:.2f}</code> &nbsp;|&nbsp; "
        f"<strong>Train / Test Split:</strong> <code>{metrics['split']['train_rows']:,}</code> / "
        f"<code>{metrics['split']['test_rows']:,}</code> (Stratified 80/20)"
        f"</div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Test ROC-AUC", f"{metrics['roc_auc']:.4f}")
    k2.metric("Test PR-AUC", f"{metrics['pr_auc']:.4f}")
    k3.metric("Test F1@Opt", f"{metrics['f1']:.4f}")
    k4.metric("Test Precision@Opt", f"{metrics['precision']:.4f}")
    k5.metric("Test Recall@Opt", f"{metrics['recall']:.4f}")

    cv_rows = []
    for name, res in metrics["cv_results"].items():
        oof_opt = res["oof_at_optimal_threshold"]
        cv_rows.append(
            {
                "Model": name,
                "CV ROC-AUC": f"{res['mean_roc_auc']:.4f} +/- {res['std_roc_auc']:.4f}",
                "CV PR-AUC": f"{res['mean_pr_auc']:.4f} +/- {res['std_pr_auc']:.4f}",
                "Opt Threshold": res["optimal_threshold"],
                "OOF F1@Opt": oof_opt["f1"],
                "OOF Precision@Opt": oof_opt["precision"],
                "OOF Recall@Opt": oof_opt["recall"],
                "OOF Cost ($)": oof_opt["total_cost"],
            }
        )

    test_rows = []
    for name, res in metrics["test_results"].items():
        d05 = res["at_default_0_5"]
        opt = res["at_optimal_threshold"]
        test_rows.append(
            {
                "Model": name,
                "ROC-AUC": opt["roc_auc"],
                "PR-AUC": opt["pr_auc"],
                "F1@0.5": d05["f1"],
                "Opt Threshold": opt["threshold"],
                "F1@Opt": opt["f1"],
                "Precision@Opt": opt["precision"],
                "Recall@Opt": opt["recall"],
                "Test Cost ($)": opt["total_cost"],
            }
        )

    t1, t2 = st.columns(2)
    with t1:
        with st.container(border=True):
            st.markdown("**5-Fold Stratified CV Comparison (Training Split)**")
            st.dataframe(pd.DataFrame(cv_rows), width="stretch", hide_index=True)
    with t2:
        with st.container(border=True):
            st.markdown("**Held-Out Test Set Comparison (20% Split)**")
            st.dataframe(pd.DataFrame(test_rows), width="stretch", hide_index=True)

    st.markdown("### Interactive Business Cost Threshold Simulator (Held-Out Test Set)")

    with st.container(border=True):
        s1, s2, s3 = st.columns(3)
        sim_threshold = s1.slider(
            "Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(metrics["optimal_threshold"]),
            step=0.01,
            key="sim_threshold",
        )
        missed_cost = s2.number_input(
            "Missed Churner Cost (FN, $)",
            min_value=1.0,
            max_value=500.0,
            value=float(metrics["cost_matrix"]["missed_churner_cost"]),
            step=5.0,
        )
        offer_cost = s3.number_input(
            "Retention Offer Cost (TP + FP, $)",
            min_value=1.0,
            max_value=200.0,
            value=float(metrics["cost_matrix"]["retention_offer_cost"]),
            step=1.0,
        )

    test_data = get_held_out_test_predictions(pipeline)
    if test_data is None:
        st.warning(f"Raw dataset not found at `{DATA_PATH}`; threshold simulation requires the test split.")
        return

    y_test, probs = test_data
    y_pred = (probs >= sim_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    offer_spend = float(offer_cost * (tp + fp))
    missed_loss = float(missed_cost * fn)
    total_cost = offer_spend + missed_loss
    no_action_cost = float(missed_cost * (tp + fn))
    savings = no_action_cost - total_cost

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Total Business Cost", f"${total_cost:,.2f}")
    r2.metric("Savings vs. No Intervention", f"${savings:,.2f}")
    r3.metric("Offer Spend (TP + FP)", f"${offer_spend:,.2f}")
    r4.metric("Missed Churner Loss (FN)", f"${missed_loss:,.2f}")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("F1 Score", f"{f1_score(y_test, y_pred, zero_division=0):.4f}")
    p2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.4f}")
    p3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.4f}")
    p4.metric("Confusion (TP / FP / FN / TN)", f"{tp} / {fp} / {fn} / {tn}")

    thresholds_grid = np.linspace(0.05, 0.95, 91)
    costs = []
    for t in thresholds_grid:
        yp = (probs >= t).astype(int)
        _, g_fp, g_fn, g_tp = confusion_matrix(y_test, yp, labels=[0, 1]).ravel()
        costs.append(float(missed_cost * g_fn + offer_cost * (g_tp + g_fp)))

    min_idx = int(np.argmin(costs))
    best_grid_t = float(thresholds_grid[min_idx])
    best_grid_cost = float(costs[min_idx])

    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        ax.plot(thresholds_grid, costs, color="#0284C7", linewidth=2.2, label="Total Business Cost ($)")
        ax.axvline(sim_threshold, color="#DC2626", linestyle="--", linewidth=1.6, label=f"Selected ({sim_threshold:.2f}: ${total_cost:,.0f})")
        ax.axvline(best_grid_t, color="#0F766E", linestyle=":", linewidth=2.0, label=f"Test Min ({best_grid_t:.2f}: ${best_grid_cost:,.0f})")
        ax.set_xlabel("Classification Probability Threshold", color="#334155")
        ax.set_ylabel("Total Cost on Held-Out Test Set ($)", color="#334155")
        ax.set_title(f"Business Cost Curve (Missed Churner = ${missed_cost:.0f}, Offer = ${offer_cost:.0f})", color="#0F172A")
        ax.legend()
        ax.grid(alpha=0.25, color="#CBD5E1")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _render_3d_universe_tab(
    pipeline: Any,
    optimal_threshold: float,
    current_customer: dict[str, Any],
    current_prob: float,
    current_risk: str,
) -> None:
    st.subheader("3D Customer Risk Universe")
    st.write(
        "Customers are segmented into real **K-Means behavioral clusters** and projected in 3D. "
        "Switch between **Clustered Behavioral Space (PCA + K-Means)** for tight cluster separation "
        "or **Tenure × Monthly Charges × Churn Risk**. The blue diamond marks your live Tab 1 customer."
    )

    if not DATA_PATH.exists():
        st.warning(f"Dataset not found at `{DATA_PATH}`; unable to populate 3D Risk Universe.")
        return

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        projection_label = c1.radio(
            "3D Projection Space",
            [
                "Clustered Behavioral Space (PCA + K-Means)",
                "Business Axes (Tenure × Monthly Charges × Risk)",
            ],
            index=0,
        )
        color_label = c2.radio(
            "Color Points By",
            ["K-Means Customer Clusters", "Risk Tier (Low / Medium / High)"],
            index=0,
        )
        show_hulls = c3.checkbox(
            "Show 3D Cluster Envelopes & Centroids",
            value=True,
        )
        sample_choice = c3.selectbox(
            "Customers Plotted",
            [250, 500, 1000, 2500, 7043],
            index=1,
            format_func=lambda n: "All 7,043 Customers" if n == 7043 else f"{n:,} Sampled Customers",
        )

        f1, f2 = st.columns(2)
        contract_filter = f1.multiselect(
            "Filter Contract Type",
            ["Month-to-month", "One year", "Two year"],
            default=["Month-to-month", "One year", "Two year"],
        )
        risk_filter = f2.multiselect(
            "Filter Risk Tier",
            ["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk", "Low Risk"],
        )

    bundle = load_3d_universe_bundle(
        pipeline,
        optimal_threshold=optimal_threshold,
        data_path=DATA_PATH,
        sample_size=int(sample_choice),
    )
    if bundle is None or bundle["df"].empty:
        st.info("No customer records available to display.")
        return

    universe_df = bundle["df"]
    filtered_df = universe_df[
        universe_df["Contract"].isin(contract_filter)
        & universe_df["risk_tier"].isin(risk_filter)
    ].reset_index(drop=True)

    current_proj = project_customer_to_universe(
        pipeline,
        current_customer,
        current_prob,
        bundle,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers Plotted", f"{len(filtered_df):,}")
    k2.metric("Cluster Silhouette Score", f"{bundle['silhouette_score']:.3f}")
    k3.metric("Tab 1 Assigned Cluster", current_proj["cluster_label"])
    k4.metric("Tab 1 Customer Risk", f"{current_prob:.1%} ({current_risk})")

    projection_mode = "pca" if projection_label.startswith("Clustered") else "business"
    color_by = "cluster" if color_label.startswith("K-Means") else "risk"

    fig = build_3d_universe_figure(
        filtered_df,
        optimal_threshold=optimal_threshold,
        current_customer=current_customer,
        current_prob=current_prob,
        current_risk=current_risk,
        projection_mode=projection_mode,
        color_by=color_by,
        show_cluster_hulls=show_hulls,
        current_projection=current_proj,
    )
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch")

    with st.container(border=True):
        st.markdown("**Discovered Customer Clusters (Real K-Means Centroids)**")
        cluster_rows = []
        for c in bundle["clusters"]:
            cluster_rows.append(
                {
                    "Cluster": f"C{c['cluster_id'] + 1}: {c['label']}",
                    "Customers": c["count"],
                    "Avg Tenure (mo)": c["mean_tenure"],
                    "Avg Monthly ($)": f"${c['mean_monthly_charges']:.2f}",
                    "Avg Predicted Churn": f"{c['mean_probability']:.1%}",
                    "Actual Churn Rate": (
                        f"{c['actual_churn_rate']:.1%}"
                        if c["actual_churn_rate"] is not None
                        else "—"
                    ),
                }
            )
        st.dataframe(pd.DataFrame(cluster_rows), width="stretch", hide_index=True)


def main() -> None:
    """Render the Telco Customer Churn Streamlit application."""
    st.set_page_config(
        page_title="Telco Customer Churn & Retention Intelligence",
        page_icon="📊",
        layout="wide",
    )
    _inject_light_theme_css()

    st.title("Telco Customer Churn & Retention Intelligence")
    st.markdown(
        "<p class='header-subtitle'>Cost-calibrated churn prediction, SHAP explainability, "
        "retention threshold optimization, and interactive 3D risk exploration.</p>",
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.error(
            f"Missing trained artifacts (`{MODEL_PATH}` or `{METRICS_PATH}`). "
            "Run `.venv\\Scripts\\python -m src.train` first."
        )
        return

    pipeline = load_model(MODEL_PATH)
    metrics = load_metrics(METRICS_PATH)
    optimal_threshold = float(metrics["optimal_threshold"])

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Single Customer Churn Risk & Drivers",
            "2. Batch CSV Upload & Predictions",
            "3. Model Metrics & Cost Simulator",
            "4. 3D Risk Universe",
        ]
    )

    with tab1:
        current_customer, current_prob, current_risk = _render_single_customer_tab(
            pipeline, optimal_threshold
        )
    with tab2:
        _render_batch_csv_tab(pipeline, optimal_threshold)
    with tab3:
        _render_metrics_simulator_tab(pipeline, metrics)
    with tab4:
        _render_3d_universe_tab(
            pipeline,
            optimal_threshold=optimal_threshold,
            current_customer=current_customer,
            current_prob=current_prob,
            current_risk=current_risk,
        )


if __name__ == "__main__":
    main()
