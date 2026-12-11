export type RiskTier = 'Low' | 'Medium' | 'High'

export interface HealthResponse {
  status: string
  estimator_name: string
  explainer_type: string
  optimal_threshold: number
  dataset_row_count: number
  feedback_count: number
}

export interface CostMetricsEntry {
  threshold: number
  roc_auc: number
  pr_auc: number
  f1: number
  precision: number
  recall: number
  tn: number
  fp: number
  fn: number
  tp: number
  total_cost: number
  avg_cost_per_customer: number
}

export interface CVModelSummary {
  cv_folds: number
  mean_roc_auc: number
  std_roc_auc: number
  mean_pr_auc: number
  std_pr_auc: number
  mean_f1_at_0_5: number
  mean_precision_at_0_5: number
  mean_recall_at_0_5: number
  optimal_threshold: number
  oof_at_default_0_5: CostMetricsEntry
  oof_at_optimal_threshold: CostMetricsEntry
}

export interface TestModelSummary {
  at_default_0_5: CostMetricsEntry
  at_optimal_threshold: CostMetricsEntry
}

export interface SegmentMetricRow {
  segment: string
  raw_value: string
  count: number
  actual_churn_rate: number
  predicted_churn_rate: number
  roc_auc: number | null
  precision: number
  recall: number
  f1: number
  false_positive_rate: number
  false_negative_rate: number
}

export interface MetricsResponse {
  dataset: string
  split: {
    train_rows: number
    test_rows: number
    test_size: number
    stratified: boolean
    random_state: number
    train_positive_rate: number
    test_positive_rate: number
  }
  cost_matrix: {
    missed_churner_cost: number
    retention_offer_cost: number
    formula: string
  }
  selection_criterion: string
  selected_model: string
  optimal_threshold: number
  roc_auc: number
  pr_auc: number
  f1: number
  precision: number
  recall: number
  test_total_cost: number
  test_avg_cost_per_customer: number
  cv_results: Record<string, CVModelSummary>
  test_results: Record<string, TestModelSummary>
  cost_summary: {
    no_intervention_cost: number
    test_total_cost: number
    net_benefit: number
    offer_spend: number
    missed_churn_loss: number
  }
  segment_evaluation: {
    Contract: SegmentMetricRow[]
    SeniorCitizen: SegmentMetricRow[]
  }
}

export interface ShapDriver {
  feature: string
  label: string
  shap_value: number
  direction: 'increases_churn' | 'reduces_churn'
  summary: string
}

export interface UniverseCustomer {
  customerID: string
  tenure: number
  MonthlyCharges: number
  TotalCharges: number
  Contract: string
  InternetService: string
  PaymentMethod: string
  SeniorCitizen: number
  actual_churn: string
  churn_probability: number
  risk_tier: RiskTier
  recommended_action: string
  top_drivers: ShapDriver[]
  coords: {
    x: number
    y: number
    z: number
  }
}

export interface UniverseResponse {
  count: number
  optimal_threshold: number
  axes: {
    x: string
    y: string
    z: string
  }
  customers: UniverseCustomer[]
}

export interface CustomerProfile {
  gender: 'Female' | 'Male'
  SeniorCitizen: 0 | 1
  Partner: 'Yes' | 'No'
  Dependents: 'Yes' | 'No'
  tenure: number
  PhoneService: 'Yes' | 'No'
  MultipleLines: 'Yes' | 'No' | 'No phone service'
  InternetService: 'DSL' | 'Fiber optic' | 'No'
  OnlineSecurity: 'Yes' | 'No' | 'No internet service'
  OnlineBackup: 'Yes' | 'No' | 'No internet service'
  DeviceProtection: 'Yes' | 'No' | 'No internet service'
  TechSupport: 'Yes' | 'No' | 'No internet service'
  StreamingTV: 'Yes' | 'No' | 'No internet service'
  StreamingMovies: 'Yes' | 'No' | 'No internet service'
  Contract: 'Month-to-month' | 'One year' | 'Two year'
  PaperlessBilling: 'Yes' | 'No'
  PaymentMethod:
    | 'Electronic check'
    | 'Mailed check'
    | 'Bank transfer (automatic)'
    | 'Credit card (automatic)'
  MonthlyCharges: number
  TotalCharges: number
}

export interface RecommendationRule {
  rule: string
  reason: string
  action: string
}

export interface PredictResponse {
  churn_probability: number
  churn_predicted: boolean
  optimal_threshold: number
  risk_tier: RiskTier
  explainer_type: string
  shap_disclaimer: string
  engineered_features: {
    avg_monthly_spend: number
    charge_delta: number
    addon_service_count: number
    is_auto_pay: number
  }
  drivers: ShapDriver[]
  plain_english_summary: {
    risk_increasing: string[]
    risk_reducing: string[]
  }
  recommended_action: string
  recommendation_rules: RecommendationRule[]
}

export interface SimulateResponse {
  baseline_probability: number
  simulated_probability: number
  probability_delta: number
  baseline_risk_tier: RiskTier
  simulated_risk_tier: RiskTier
  risk_tier_changed: boolean
  optimal_threshold: number
  modified_fields: Array<{
    field: string
    baseline_value: string | number
    simulated_value: string | number
  }>
}

export interface BatchScoredRow {
  customerID: string
  tenure: number
  MonthlyCharges: number
  Contract: string
  InternetService: string
  PaymentMethod: string
  churn_probability: number
  churn_predicted: boolean
  risk_tier: RiskTier
  recommended_action: string
}

export interface BatchPredictResponse {
  total_rows: number
  high_risk_count: number
  medium_risk_count: number
  low_risk_count: number
  estimated_revenue_at_risk: number
  optimal_threshold: number
  rows: BatchScoredRow[]
}

export interface FeedbackEntry {
  customer_label: string
  predicted_probability: number
  observed_churned: boolean
  notes: string
  recorded_at: string
}

export interface FeedbackListResponse {
  count: number
  entries: FeedbackEntry[]
}
