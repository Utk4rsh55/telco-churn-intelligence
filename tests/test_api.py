"""Automated API tests for api/main.py."""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as api_main


@pytest.fixture(scope="module")
def _base_client() -> TestClient:
    """Create a module-scoped FastAPI TestClient so startup runs once."""
    with TestClient(api_main.app) as test_client:
        yield test_client


@pytest.fixture
def client(
    _base_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    """Isolate feedback_log.csv per test while reusing initialized model state."""
    monkeypatch.setattr(api_main, "FEEDBACK_PATH", tmp_path / "feedback_log.csv")
    return _base_client


def _sample_customer_payload() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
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
        "MonthlyCharges": 95.0,
        "TotalCharges": 285.0,
    }


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["estimator_name"] == "LogisticRegression"
    assert data["optimal_threshold"] == pytest.approx(0.51)
    assert data["dataset_row_count"] == 7043
    assert data["feedback_count"] == 0


def test_metrics_endpoint_includes_segments_and_cost_summary(client: TestClient) -> None:
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "selected_model" in data
    assert "cost_summary" in data
    assert data["cost_summary"]["net_benefit"] > 0
    assert "segment_evaluation" in data
    assert len(data["segment_evaluation"]["Contract"]) == 3
    assert len(data["segment_evaluation"]["SeniorCitizen"]) == 2


def test_universe_endpoint_returns_real_coordinates_and_drivers(client: TestClient) -> None:
    resp = client.get("/api/customers/universe?limit=25")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 25
    assert len(data["customers"]) == 25

    sample = data["customers"][0]
    assert -4.0 <= sample["coords"]["x"] <= 4.0
    assert 0.0 <= sample["coords"]["y"] <= 4.5
    assert -4.0 <= sample["coords"]["z"] <= 4.0
    assert sample["risk_tier"] in {"Low", "Medium", "High"}
    assert len(sample["top_drivers"]) == 3

    invalid = client.get("/api/customers/universe?limit=5000")
    assert invalid.status_code == 422


def test_predict_endpoint_shap_and_non_gated_recommendations(client: TestClient) -> None:
    payload = _sample_customer_payload()
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["risk_tier"] in {"Low", "Medium", "High"}
    assert "associations" in data["shap_disclaimer"].lower()
    assert len(data["drivers"]) > 0
    assert len(data["recommendation_rules"]) > 0
    assert "avg_monthly_spend" in data["engineered_features"]

    # Ensure changing gender or SeniorCitizen does not gate/deny retention rules
    senior_payload = {**payload, "gender": "Male", "SeniorCitizen": 1}
    senior_resp = client.post("/api/predict", json=senior_payload)
    assert senior_resp.status_code == 200
    assert senior_resp.json()["recommendation_rules"] == data["recommendation_rules"]

    bad_payload = {**payload, "tenure": -5}
    assert client.post("/api/predict", json=bad_payload).status_code == 422


def test_simulate_endpoint_computes_probability_delta(client: TestClient) -> None:
    baseline = _sample_customer_payload()
    modified = {
        "Contract": "Two year",
        "PaymentMethod": "Bank transfer (automatic)",
    }
    resp = client.post("/api/simulate", json={"baseline": baseline, "modified": modified})
    assert resp.status_code == 200
    data = resp.json()

    assert data["simulated_probability"] < data["baseline_probability"]
    assert data["probability_delta"] == pytest.approx(
        round(data["simulated_probability"] - data["baseline_probability"], 4),
        abs=1e-4,
    )
    changed_fields = {item["field"] for item in data["modified_fields"]}
    assert changed_fields == {"Contract", "PaymentMethod"}


def test_predict_batch_endpoint_scores_and_validates_csv(client: TestClient) -> None:
    df = pd.DataFrame(
        [
            {"customerID": "CUST-1", **_sample_customer_payload()},
            {
                "customerID": "CUST-2",
                **_sample_customer_payload(),
                "tenure": 60,
                "Contract": "Two year",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 55.0,
                "TotalCharges": 3300.0,
            },
        ]
    )
    csv_buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    resp = client.post(
        "/api/predict-batch",
        files={"file": ("batch.csv", csv_buf, "text/csv")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_rows"] == 2
    assert (
        data["high_risk_count"] + data["medium_risk_count"] + data["low_risk_count"]
        == 2
    )
    assert len(data["rows"]) == 2

    # Missing required columns -> 400
    bad_csv = io.BytesIO(b"customerID,tenure\nA1,5\n")
    bad_resp = client.post(
        "/api/predict-batch",
        files={"file": ("invalid.csv", bad_csv, "text/csv")},
    )
    assert bad_resp.status_code == 400


def test_feedback_post_and_get_endpoints(client: TestClient) -> None:
    empty_resp = client.get("/api/feedback")
    assert empty_resp.status_code == 200
    assert empty_resp.json()["count"] == 0

    create_resp = client.post(
        "/api/feedback",
        json={
            "customer_label": "CUST-901",
            "predicted_probability": 0.78,
            "observed_churned": True,
            "notes": "Customer declined $15 retention offer.",
        },
    )
    assert create_resp.status_code == 201
    assert create_resp.json()["total_feedback_count"] == 1

    list_resp = client.get("/api/feedback")
    assert list_resp.status_code == 200
    entries = list_resp.json()["entries"]
    assert len(entries) == 1
    assert entries[0]["customer_label"] == "CUST-901"
    assert entries[0]["observed_churned"] is True
