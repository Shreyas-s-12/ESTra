"""Evaluation of the saved XGBoost model strictly on the untouched patient-level test set."""

from __future__ import annotations

import json
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from backend.utils import get_logger
from backend.xgboost_model import load_saved_xgboost_model
from config import (
    EVALUATION_METRICS_CSV,
    EVALUATION_METRICS_JSON,
    PREPROCESSED_SPLITS_CACHE_PATH,
    ensure_app_directories,
)

LOGGER = get_logger("ESTra.Evaluation")


def evaluate_on_test_set(threshold: float = 0.50) -> Dict[str, Any]:
    """Compute classification metrics, ROC/PR curves, confusion matrix, and feature importance on test split."""
    ensure_app_directories()
    if not PREPROCESSED_SPLITS_CACHE_PATH.is_file():
        raise FileNotFoundError(
            "Preprocessed split cache not found. Run Data Preprocessing first."
        )

    model, model_meta = load_saved_xgboost_model()
    bundle = joblib.load(PREPROCESSED_SPLITS_CACHE_PATH)

    X_test: np.ndarray = bundle["X_test"]
    y_test: np.ndarray = bundle["y_test"]
    meta_test: pd.DataFrame = bundle["meta_test"]
    feature_names = list(bundle["feature_names"])

    if len(feature_names) != X_test.shape[1]:
        raise ValueError("Feature dimension mismatch between test data and saved model.")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(np.int32)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auroc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else float("nan")
    auprc = float(average_precision_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else float("nan")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)

    # Model-specific predictive feature importance (gain-based via XGBoost)
    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    # Map f0, f1... or direct names
    fi_rows = []
    for idx, fname in enumerate(feature_names):
        score = gain_scores.get(fname, gain_scores.get(f"f{idx}", 0.0))
        fi_rows.append({"feature": fname, "importance_gain": float(score)})
    fi_df = (
        pd.DataFrame(fi_rows)
        .sort_values("importance_gain", ascending=False)
        .reset_index(drop=True)
    )

    test_patients = int(meta_test["PatientID"].nunique()) if "PatientID" in meta_test.columns else 0

    metrics_dict: Dict[str, Any] = {
        "evaluation_split": "Untouched Patient-Level Test Set",
        "threshold": float(threshold),
        "test_patients": test_patients,
        "test_observations": int(len(y_test)),
        "test_positive_obs": int((y_test == 1).sum()),
        "test_negative_obs": int((y_test == 0).sum()),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall_sensitivity": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "model_trained_at": model_meta.get("trained_at", "Unknown"),
    }

    with open(EVALUATION_METRICS_JSON, "w", encoding="utf-8") as fh:
        json.dump(metrics_dict, fh, indent=2)

    flat_rows = [
        {"metric": k, "value": v}
        for k, v in metrics_dict.items()
        if k != "confusion_matrix"
    ] + [
        {"metric": "TN", "value": tn},
        {"metric": "FP", "value": fp},
        {"metric": "FN", "value": fn},
        {"metric": "TP", "value": tp},
    ]
    pd.DataFrame(flat_rows).to_csv(EVALUATION_METRICS_CSV, index=False)

    return {
        "metrics": metrics_dict,
        "cm_matrix": cm,
        "roc_curve": {"fpr": fpr, "tpr": tpr, "auroc": auroc},
        "pr_curve": {"precision": pr_prec, "recall": pr_rec, "auprc": auprc},
        "feature_importance_df": fi_df,
    }
