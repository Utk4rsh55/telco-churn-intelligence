"""Model training, 5-fold stratified CV comparison, threshold optimization, and export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.pipeline import DEFAULT_DATA_PATH, build_pipeline, load_and_split_data

MISSED_CHURNER_COST = 65.0
RETENTION_OFFER_COST = 15.0
DEFAULT_MODELS_DIR = Path("models")
PIPELINE_FILENAME = "churn_pipeline.joblib"
METRICS_FILENAME = "metrics.json"


def compute_business_cost(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    missed_churner_cost: float = MISSED_CHURNER_COST,
    retention_offer_cost: float = RETENTION_OFFER_COST,
) -> dict[str, float | int]:
    """Compute confusion counts and total retention campaign cost.

    Cost model:
    - Missed churner (FN): ``$65`` per missed churner.
    - Retention offer (TP + FP): ``$15`` per customer predicted to churn.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(missed_churner_cost * fn + retention_offer_cost * (tp + fp))
    avg_cost = total_cost / float(len(y_true)) if len(y_true) > 0 else 0.0
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost": round(total_cost, 2),
        "avg_cost_per_customer": round(avg_cost, 4),
    }


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, F1, Precision, Recall, and business cost."""
    y_pred = (y_prob >= threshold).astype(int)
    cost_stats = compute_business_cost(y_true, y_pred)
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        **cost_stats,
    }


def find_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
    missed_churner_cost: float = MISSED_CHURNER_COST,
    retention_offer_cost: float = RETENTION_OFFER_COST,
) -> tuple[float, dict[str, float | int]]:
    """Find the probability threshold minimizing total business cost."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 181)

    best_threshold = 0.5
    best_stats: dict[str, float | int] | None = None

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        stats = compute_business_cost(
            y_true,
            y_pred,
            missed_churner_cost=missed_churner_cost,
            retention_offer_cost=retention_offer_cost,
        )
        if best_stats is None or stats["total_cost"] < best_stats["total_cost"]:
            best_threshold = float(thresh)
            best_stats = stats

    assert best_stats is not None
    return round(best_threshold, 4), best_stats


def get_candidate_model_factories(
    random_state: int = 42,
) -> dict[str, Callable[[pd.Series | np.ndarray], Any]]:
    """Return candidate classifier constructors keyed by model name."""

    def make_logistic_regression(_y: pd.Series | np.ndarray) -> LogisticRegression:
        return LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )

    def make_random_forest(_y: pd.Series | np.ndarray) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )

    def make_xgboost(y: pd.Series | np.ndarray) -> XGBClassifier:
        y_arr = np.asarray(y)
        neg_count = int((y_arr == 0).sum())
        pos_count = int((y_arr == 1).sum())
        scale_pos_weight = neg_count / max(pos_count, 1)
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )

    return {
        "LogisticRegression": make_logistic_regression,
        "RandomForestClassifier": make_random_forest,
        "XGBClassifier": make_xgboost,
    }


def evaluate_model_cv(
    model_factory: Callable[[pd.Series | np.ndarray], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run 5-fold stratified CV on training data and collect OOF probabilities."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(X_train), dtype=float)
    fold_metrics: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]

        estimator = model_factory(y_fold_train)
        pipeline = build_pipeline(clone(estimator))
        pipeline.fit(X_fold_train, y_fold_train)

        val_probs = pipeline.predict_proba(X_fold_val)[:, 1]
        oof_probs[val_idx] = val_probs

        metrics = compute_classification_metrics(y_fold_val, val_probs, threshold=0.5)
        metrics["fold"] = fold_idx
        fold_metrics.append(metrics)

    optimal_threshold, _ = find_optimal_threshold(y_train, oof_probs)
    oof_default_metrics = compute_classification_metrics(y_train, oof_probs, threshold=0.5)
    oof_optimal_metrics = compute_classification_metrics(
        y_train, oof_probs, threshold=optimal_threshold
    )

    summary = {
        "cv_folds": n_splits,
        "mean_roc_auc": round(float(np.mean([m["roc_auc"] for m in fold_metrics])), 4),
        "std_roc_auc": round(float(np.std([m["roc_auc"] for m in fold_metrics])), 4),
        "mean_pr_auc": round(float(np.mean([m["pr_auc"] for m in fold_metrics])), 4),
        "std_pr_auc": round(float(np.std([m["pr_auc"] for m in fold_metrics])), 4),
        "mean_f1_at_0_5": round(float(np.mean([m["f1"] for m in fold_metrics])), 4),
        "mean_precision_at_0_5": round(
            float(np.mean([m["precision"] for m in fold_metrics])), 4
        ),
        "mean_recall_at_0_5": round(float(np.mean([m["recall"] for m in fold_metrics])), 4),
        "optimal_threshold": optimal_threshold,
        "oof_at_default_0_5": oof_default_metrics,
        "oof_at_optimal_threshold": oof_optimal_metrics,
    }
    return summary, oof_probs


def train_and_evaluate(
    data_path: str | Path = DEFAULT_DATA_PATH,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train candidate models, compare via 5-fold CV, evaluate on test set, and save outputs."""
    X_train, X_test, y_train, y_test = load_and_split_data(
        data_path=data_path,
        test_size=0.2,
        random_state=random_state,
    )

    model_factories = get_candidate_model_factories(random_state=random_state)
    cv_results: dict[str, Any] = {}
    test_results: dict[str, Any] = {}
    fitted_pipelines: dict[str, Any] = {}

    for model_name, factory in model_factories.items():
        cv_summary, _ = evaluate_model_cv(
            factory,
            X_train,
            y_train,
            n_splits=5,
            random_state=random_state,
        )
        cv_results[model_name] = cv_summary

        full_estimator = factory(y_train)
        pipeline = build_pipeline(full_estimator)
        pipeline.fit(X_train, y_train)
        fitted_pipelines[model_name] = pipeline

        test_probs = pipeline.predict_proba(X_test)[:, 1]
        opt_thresh = cv_summary["optimal_threshold"]
        test_results[model_name] = {
            "at_default_0_5": compute_classification_metrics(y_test, test_probs, threshold=0.5),
            "at_optimal_threshold": compute_classification_metrics(
                y_test, test_probs, threshold=opt_thresh
            ),
        }

    selected_model = max(
        cv_results.keys(),
        key=lambda name: (
            cv_results[name]["mean_roc_auc"],
            cv_results[name]["mean_pr_auc"],
        ),
    )

    best_pipeline = fitted_pipelines[selected_model]
    best_threshold = cv_results[selected_model]["optimal_threshold"]
    best_test_metrics = test_results[selected_model]["at_optimal_threshold"]

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = out_dir / PIPELINE_FILENAME
    metrics_path = out_dir / METRICS_FILENAME

    joblib.dump(best_pipeline, pipeline_path)

    metrics_payload: dict[str, Any] = {
        "dataset": str(data_path).replace("\\", "/"),
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": 0.2,
            "stratified": True,
            "random_state": random_state,
            "train_positive_rate": round(float(y_train.mean()), 4),
            "test_positive_rate": round(float(y_test.mean()), 4),
        },
        "cost_matrix": {
            "missed_churner_cost": MISSED_CHURNER_COST,
            "retention_offer_cost": RETENTION_OFFER_COST,
            "formula": "65 * FN + 15 * (TP + FP)",
        },
        "selection_criterion": "highest_5fold_cv_mean_roc_auc",
        "selected_model": selected_model,
        "optimal_threshold": best_threshold,
        "roc_auc": best_test_metrics["roc_auc"],
        "pr_auc": best_test_metrics["pr_auc"],
        "f1": best_test_metrics["f1"],
        "precision": best_test_metrics["precision"],
        "recall": best_test_metrics["recall"],
        "test_total_cost": best_test_metrics["total_cost"],
        "test_avg_cost_per_customer": best_test_metrics["avg_cost_per_customer"],
        "cv_results": cv_results,
        "test_results": test_results,
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def print_comparison_report(metrics: dict[str, Any]) -> None:
    """Print readable 5-fold CV and held-out test comparison tables."""
    print("\n=== 5-Fold Stratified CV Comparison (Training Split) ===")
    cv_rows = []
    for name, res in metrics["cv_results"].items():
        oof_opt = res["oof_at_optimal_threshold"]
        cv_rows.append(
            {
                "Model": name,
                "CV ROC-AUC": f"{res['mean_roc_auc']:.4f} +/- {res['std_roc_auc']:.4f}",
                "CV PR-AUC": f"{res['mean_pr_auc']:.4f} +/- {res['std_pr_auc']:.4f}",
                "Opt Thresh": f"{res['optimal_threshold']:.4f}",
                "OOF F1@Opt": f"{oof_opt['f1']:.4f}",
                "OOF Prec@Opt": f"{oof_opt['precision']:.4f}",
                "OOF Rec@Opt": f"{oof_opt['recall']:.4f}",
                "OOF Cost($)": f"{oof_opt['total_cost']:.2f}",
            }
        )
    print(pd.DataFrame(cv_rows).to_string(index=False))

    print("\n=== Held-Out Test Set Comparison (20% Split) ===")
    test_rows = []
    for name, res in metrics["test_results"].items():
        d05 = res["at_default_0_5"]
        opt = res["at_optimal_threshold"]
        test_rows.append(
            {
                "Model": name,
                "ROC-AUC": f"{opt['roc_auc']:.4f}",
                "PR-AUC": f"{opt['pr_auc']:.4f}",
                "F1@0.5": f"{d05['f1']:.4f}",
                "Opt Thresh": f"{opt['threshold']:.4f}",
                "F1@Opt": f"{opt['f1']:.4f}",
                "Prec@Opt": f"{opt['precision']:.4f}",
                "Rec@Opt": f"{opt['recall']:.4f}",
                "Cost@Opt($)": f"{opt['total_cost']:.2f}",
            }
        )
    print(pd.DataFrame(test_rows).to_string(index=False))
    print(
        f"\nSelected model: {metrics['selected_model']} "
        f"(optimal threshold = {metrics['optimal_threshold']:.4f}, "
        f"test ROC-AUC = {metrics['roc_auc']:.4f}, "
        f"test PR-AUC = {metrics['pr_auc']:.4f}, "
        f"test cost = ${metrics['test_total_cost']:.2f})"
    )


if __name__ == "__main__":
    results = train_and_evaluate()
    print_comparison_report(results)
