"""Evaluation of the saved XGBoost model strictly on the untouched 30% patient-level test set."""

from __future__ import annotations

from datetime import datetime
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
from backend.xgboost_model import load_verified_model
from config import (
    CONFUSION_MATRIX_PNG,
    EVALUATION_METRICS_CSV,
    EVALUATION_METRICS_JSON,
    FEATURE_IMPORTANCE_PNG,
    MODEL_EVAL_REPORT_TXT,
    PR_CURVE_PNG,
    PREPROCESSED_SPLITS_CACHE_PATH,
    ROC_CURVE_PNG,
    ensure_app_directories,
)

LOGGER = get_logger("ESTra.Evaluation")


def _save_evaluation_artifacts(eval_result: Dict[str, Any]) -> None:
    """Save metrics, 4 evaluation PNG figures, and narrative evaluation report under results/."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = eval_result["metrics"]
    cm = eval_result["cm_matrix"]
    roc = eval_result["roc_curve"]
    pr = eval_result["pr_curve"]
    fi_top = eval_result["feature_importance_df"].head(15).iloc[::-1]

    # 1. Confusion Matrix PNG
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted 0", "Predicted 1"])
    ax.set_yticklabels(["Actual 0", "Actual 1"])
    thresh_c = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            txt_col = "#FFFFFF" if cm[i, j] > thresh_c else "#0F172A"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=txt_col, fontsize=11, fontweight="bold")
    ax.set_title(f"Confusion Matrix (Threshold = {m['threshold']:.2f})")
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PNG)
    plt.close(fig)

    # 2. ROC Curve PNG
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=150)
    if len(roc["fpr"]) > 0:
        ax.plot(roc["fpr"], roc["tpr"], color="#2563EB", linewidth=2.2, label=f"XGBoost (AUROC = {roc['auroc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Random Baseline")
    ax.set_title("ROC Curve (Untouched Held-Out 30% Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ROC_CURVE_PNG)
    plt.close(fig)

    # 3. Precision-Recall Curve PNG
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=150)
    if len(pr["recall"]) > 0:
        ax.plot(pr["recall"], pr["precision"], color="#06B6D4", linewidth=2.2, label=f"XGBoost (AUPRC = {pr['auprc']:.4f})")
    pos_rate = m["test_positive_obs"] / max(1, m["test_observations"])
    ax.axhline(pos_rate, linestyle="--", color="#D97706", linewidth=1.2, label=f"Prevalence = {pos_rate:.4f}")
    ax.set_title("Precision-Recall Curve (Untouched Held-Out 30% Test Set)")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(PR_CURVE_PNG)
    plt.close(fig)

    # 4. Feature Importance PNG
    fig, ax = plt.subplots(figsize=(7.0, 5.2), dpi=150)
    ax.barh(fi_top["feature"], fi_top["importance_gain"], color="#2563EB")
    ax.set_title("Top 15 Model-Specific Feature Importances (Gain)")
    ax.set_xlabel("XGBoost Gain (Predictive Importance, Not Clinical Causation)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FEATURE_IMPORTANCE_PNG)
    plt.close(fig)

    # 5. Text Report
    cm_d = m["confusion_matrix"]
    lines = [
        "=" * 78,
        "ESTra — HELD-OUT TEST SET MODEL EVALUATION REPORT",
        "=" * 78,
        f"Evaluated At: {m['evaluated_at']}",
        f"Dataset Scope: {m['dataset_scope']}",
        f"Evaluation Split: {m['evaluation_split']}",
        f"Model Trained At: {m['model_trained_at']}",
        f"Classification Threshold: {m['threshold']:.2f}",
        "",
        "TEST COHORT SUMMARY",
        f"   Test Patients: {m['test_patients']:,}",
        f"   Test Observations: {m['test_observations']:,}",
        f"   Positive Observations (SepsisLabel=1): {m['test_positive_obs']:,}",
        f"   Negative Observations (SepsisLabel=0): {m['test_negative_obs']:,}",
        "",
        "CLASSIFICATION METRICS",
        f"   Accuracy:    {m['accuracy']:.4f}",
        f"   Precision:   {m['precision']:.4f}",
        f"   Recall/Sens: {m['recall_sensitivity']:.4f}",
        f"   Specificity: {m['specificity']:.4f}",
        f"   F1-Score:    {m['f1_score']:.4f}",
        f"   AUROC:       {m['auroc'] if not np.isnan(m['auroc']) else 'N/A'}",
        f"   AUPRC:       {m['auprc'] if not np.isnan(m['auprc']) else 'N/A'}",
        "",
        "CONFUSION MATRIX",
        f"   TN={cm_d['tn']:,} | FP={cm_d['fp']:,} | FN={cm_d['fn']:,} | TP={cm_d['tp']:,}",
        "",
        "TOP 10 GAIN-BASED FEATURES (MODEL-SPECIFIC)",
    ]
    for row in eval_result["feature_importance_df"].head(10).itertuples(index=False):
        lines.append(f"   {row.feature:<24s} gain={row.importance_gain:.4f}")
    lines.append("=" * 78)
    MODEL_EVAL_REPORT_TXT.write_text("\n".join(lines), encoding="utf-8")


def evaluate_on_test_set(threshold: float = 0.50) -> Dict[str, Any]:
    """Load saved XGBoost + preprocessing artifacts and evaluate strictly on untouched test split."""
    ensure_app_directories()
    if not PREPROCESSED_SPLITS_CACHE_PATH.is_file():
        raise FileNotFoundError(
            "Preprocessed split cache not found. Run 70:30 Preprocessing first."
        )

    verified = load_verified_model(diagnostic_log=False)
    model = verified["model"]
    model_meta = verified["model_metadata"]
    bundle = joblib.load(PREPROCESSED_SPLITS_CACHE_PATH)

    X_test_all: np.ndarray = bundle["X_test"]
    y_test_all: np.ndarray = bundle["y_test"]
    meta_test_all: pd.DataFrame = bundle["meta_test"].reset_index(drop=True)
    bundle_features = list(bundle["feature_names"])

    expected_features = verified["feature_names"]
    if bundle_features != expected_features:
        missing = [f for f in expected_features if f not in bundle_features]
        if missing:
            raise ValueError(
                f"Feature schema mismatch between test bundle and saved model (missing: {missing[:5]})."
            )
        col_idx = [bundle_features.index(f) for f in expected_features]
        X_test_all = X_test_all[:, col_idx]

    trained_scope = str(model_meta.get("dataset_scope", "Combined (A + B)"))
    if trained_scope in ("Training Set A", "Training Set B"):
        mask = (meta_test_all["Dataset"] == trained_scope).to_numpy()
        X_test = X_test_all[mask]
        y_test = y_test_all[mask]
        meta_test = meta_test_all.loc[mask].reset_index(drop=True)
    else:
        X_test = X_test_all
        y_test = y_test_all
        meta_test = meta_test_all

    if len(y_test) == 0:
        raise ValueError(f"No held-out test observations found for scope '{trained_scope}'.")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= float(threshold)).astype(np.int32)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    has_both_classes = len(np.unique(y_test)) > 1
    auroc = float(roc_auc_score(y_test, y_prob)) if has_both_classes else float("nan")
    auprc = float(average_precision_score(y_test, y_prob)) if has_both_classes else float("nan")

    if has_both_classes:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)
    else:
        fpr, tpr = np.array([]), np.array([])
        pr_prec, pr_rec = np.array([]), np.array([])

    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    fi_rows = []
    for idx, fname in enumerate(expected_features):
        score = gain_scores.get(fname, gain_scores.get(f"f{idx}", 0.0))
        fi_rows.append({"feature": fname, "importance_gain": float(score)})
    fi_df = (
        pd.DataFrame(fi_rows)
        .sort_values("importance_gain", ascending=False)
        .reset_index(drop=True)
    )

    test_patients = int(meta_test["PatientID"].nunique()) if "PatientID" in meta_test.columns else 0

    metrics_dict: Dict[str, Any] = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_scope": trained_scope,
        "evaluation_split": "Untouched Held-Out Patient-Level Test Set (30%)",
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
        "auroc": round(auroc, 4) if not np.isnan(auroc) else None,
        "auprc": round(auprc, 4) if not np.isnan(auprc) else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "model_trained_at": model_meta.get("trained_at", "Unknown"),
        "model_version": model_meta.get("model_version", "1.0.0"),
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

    eval_result = {
        "metrics": metrics_dict,
        "cm_matrix": cm,
        "roc_curve": {"fpr": fpr, "tpr": tpr, "auroc": auroc},
        "pr_curve": {"precision": pr_prec, "recall": pr_rec, "auprc": auprc},
        "feature_importance_df": fi_df,
    }
    _save_evaluation_artifacts(eval_result)

    LOGGER.info(
        "Test evaluation complete (%s): AUROC=%s, AUPRC=%s, F1=%.4f",
        trained_scope,
        metrics_dict["auroc"],
        metrics_dict["auprc"],
        metrics_dict["f1_score"],
    )
    return eval_result


def load_saved_evaluation_metrics() -> Dict[str, Any] | None:
    """Return saved test evaluation metrics JSON if present and valid."""
    if not EVALUATION_METRICS_JSON.is_file():
        return None
    try:
        with open(EVALUATION_METRICS_JSON, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if "accuracy" in data and "test_observations" in data:
            return data
    except Exception:  # noqa: BLE001
        return None
    return None
