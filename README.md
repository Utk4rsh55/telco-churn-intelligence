# Telco Customer Churn Prediction & Retention Optimizer

End-to-end customer churn prediction, business-cost threshold optimization, and SHAP explainability pipeline built on the Telco Customer Churn dataset (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 customers, 26.54% churn rate).

## Repository Structure

```text
├── GEMINI.md                  # Project architecture & modeling rules
├── README.md                  # Setup, modeling summary, and deployment guide
├── requirements.txt           # Pinned Python dependencies from .venv
├── data/
│   └── raw/
│       └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── churn_pipeline.joblib  # Fitted feature + ColumnTransformer + classifier pipeline
│   └── metrics.json           # 5-fold CV, held-out test metrics, and cost threshold results
├── src/
│   ├── features.py            # Stateless data hygiene & domain feature engineering
│   ├── pipeline.py            # ColumnTransformer, Pipeline builder, stratified split loader
│   └── train.py               # 5-fold CV comparison, cost threshold tuning, model export
├── app/
│   └── streamlit_app.py       # Fallback 3-tab Streamlit UI with SHAP explainability & cost simulator
├── api/
│   └── main.py                # FastAPI backend (predictions, 3D universe, batch CSV, diagnostics, feedback)
├── frontend/                  # React + Vite + TypeScript + Tailwind + Three.js interactive web UI
└── tests/
    ├── test_pipeline.py       # ML pipeline, SHAP, and Streamlit helper tests (pytest)
    └── test_api.py            # FastAPI endpoint integration tests (pytest)
```

## Pipeline Architecture & Data Hygiene

1. **Leak-Free Data Hygiene (`src/features.py`)**
   - Drops the identifier column `customerID`.
   - Converts `TotalCharges` with `pd.to_numeric(..., errors="coerce")`, filling `NaN` values where `tenure == 0` (11 rows) with `0.0`.
   - Maps `Churn` (`"Yes"` → `1`, `"No"` → `0`).
2. **Stratified Train/Test Split (`src/pipeline.py`)**
   - Splits data 80/20 (`5,634` train / `1,409` test) via `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` **before** fitting any preprocessing or model parameters.
3. **Engineered Features (`src/features.py`)**
   - `avg_monthly_spend`: `TotalCharges / tenure` when `tenure > 0`, else `MonthlyCharges` (prevents division by zero for month-0 customers).
   - `charge_delta`: `MonthlyCharges - avg_monthly_spend` (captures recent bill increases or decreases relative to historical average).
   - `addon_service_count`: Count (`0`–`6`) of active (`"Yes"`) internet add-on services across `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, and `StreamingMovies`.
   - `is_auto_pay`: Binary flag (`1` for `Bank transfer (automatic)` or `Credit card (automatic)`, else `0`).
4. **Preprocessing & Model Pipeline (`src/pipeline.py`)**
   - `TelcoFeatureEngineer` → `ColumnTransformer` (`SimpleImputer(strategy="median")` + `StandardScaler()` for numeric features; `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for categorical features) → classifier.

## Business Cost Threshold Tuning

Instead of relying on a fixed `0.50` probability cutoff, `src/train.py` tunes the decision threshold on 5-fold out-of-fold (OOF) training predictions to minimize total retention campaign cost:

$$\text{Total Cost} = 65 \times \text{FN} + 15 \times (\text{TP} + \text{FP})$$

- **Missed churner (`FN`)**: `\$65`
- **Retention offer (`TP + FP`)**: `\$15`

For the selected `LogisticRegression` model, threshold optimization selects `0.5100` (reducing OOF cost from `\$54,165.00` at `0.50` to `\$53,950.00`, and held-out test cost from `\$13,965.00` at `0.50` to `\$13,960.00`).

## Model Comparison (`models/metrics.json`)

### 5-Fold Stratified Cross-Validation (Training Split: 5,634 rows)

| Model | CV ROC-AUC | CV PR-AUC | CV F1@0.5 | Opt Threshold | OOF F1@Opt | OOF Precision@Opt | OOF Recall@Opt | OOF Cost (\$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression(class_weight='balanced')` | **0.8454 ± 0.0124** | 0.6578 ± 0.0191 | 0.6279 | 0.5100 | **0.6319** | **0.5248** | 0.7940 | **53,950.00** |
| `RandomForestClassifier(class_weight='balanced')` | 0.8274 ± 0.0094 | 0.6164 ± 0.0312 | 0.6097 | 0.3050 | 0.6031 | 0.4699 | **0.8415** | 55,560.00 |
| `XGBClassifier(scale_pos_weight)` | 0.8447 ± 0.0088 | **0.6631 ± 0.0187** | **0.6302** | 0.4250 | 0.6218 | 0.5002 | 0.8214 | 54,180.00 |

### Held-Out Test Set (20% Split: 1,409 rows)

| Model | ROC-AUC | PR-AUC | F1@0.5 | Opt Threshold | F1@Opt | Precision@Opt | Recall@Opt | Cost@Opt (\$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` *(selected)* | 0.8414 | 0.6319 | 0.6143 | 0.5100 | 0.6159 | **0.5096** | 0.7781 | 13,960.00 |
| `RandomForestClassifier` | 0.8265 | 0.6192 | 0.5978 | 0.3050 | 0.6071 | 0.4738 | **0.8449** | 13,775.00 |
| `XGBClassifier` | **0.8454** | **0.6609** | **0.6275** | 0.4250 | **0.6203** | 0.4937 | 0.8342 | **13,510.00** |

> **Selected model:** `LogisticRegression` (chosen by highest 5-fold CV mean ROC-AUC = `0.8454`, without peeking at the held-out test set). Baseline at `0.50` threshold on the test set: `F1 = 0.6143`, `Precision = 0.5052`, `Recall = 0.7834`, `Cost = \$13,965.00`; final tuned threshold (`0.5100`): `F1 = 0.6159`, `Precision = 0.5096`, `Recall = 0.7781`, `Cost = \$13,960.00`.

## Local Setup & Run Commands

### 1. Create virtual environment & install dependencies
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

### 2. Train models, run CV, and export artifacts
```powershell
.venv\Scripts\python -m src.train
```
Generates `models/churn_pipeline.joblib` and `models/metrics.json`.

### 3. Run automated tests
```powershell
.venv\Scripts\pytest -v
```

### 4. Launch the 3D Telco Customer Churn & Retention Intelligence Platform (FastAPI + React)
Start the FastAPI backend (port `8000`):
```powershell
.venv\Scripts\uvicorn api.main:app --reload --port 8000
```

In a second terminal, install frontend dependencies (first time only) and start Vite (port `5173`):
```powershell
npm --prefix frontend install
npm --prefix frontend run dev
```

### 5. Launch the Streamlit fallback app
```powershell
.venv\Scripts\streamlit run app/streamlit_app.py
```
Includes three tabs:
1. **Single Customer Churn Risk & Drivers** (probability, risk tier, retention recommendation, and SHAP drivers via `LinearExplainer` or `TreeExplainer`).
2. **Batch CSV Upload & Predictions** (bulk scoring and downloadable `churn_predictions.csv`).
3. **Model Metrics & Interactive Business Cost Threshold Simulator** (CV/test tables and live threshold/cost sensitivity curve).

## Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (make sure `.venv/` stays ignored via `.gitignore`, and commit `app/streamlit_app.py`, `src/`, `models/churn_pipeline.joblib`, `models/metrics.json`, `requirements.txt`, and `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` so the SHAP background sample and interactive simulator are available).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app** → **Deploy a public/private app from GitHub**.
3. Select your repository and branch, and set **Main file path** to:
   ```text
   app/streamlit_app.py
   ```
4. Confirm `requirements.txt` is detected at the repository root (note: select a compatible Python version matching the pinned packages, or relax exact patch pins if deploying on an older Python runtime) and click **Deploy**.
