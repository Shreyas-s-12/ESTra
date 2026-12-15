"""Dynamic SHAP TreeExplainer & feature importance module reusing ESTra verified XGBoost artifacts."""

from __future__ import annotations

from functools import lru_cache
import threading
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from backend.clinical_trends import describe_feature
from backend.xgboost_model import load_verified_model
from config import CLINICAL_COLUMNS, PREPROCESSED_SPLITS_CACHE_PATH

_EXPLAINER_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def _get_tree_explainer(model_stamp: str):
    """Build or retrieve cached SHAP TreeExplainer matching current verified XGBoost model."""
    import shap

    verified = load_verified_model(diagnostic_log=False)
    model = verified["model"]
    explainer = shap.TreeExplainer(model)
    return explainer


def _compute_shap_matrix(model: xgb.XGBClassifier, X: np.ndarray, feature_names: List[str], model_stamp: str) -> tuple[np.ndarray, float]:
    """Compute exact TreeSHAP values via shap.TreeExplainer with native XGBoost fallback."""
    try:
        with _EXPLAINER_LOCK:
            explainer = _get_tree_explainer(model_stamp)
            sv = explainer.shap_values(X)
            base_val = float(np.asarray(explainer.expected_value).ravel()[0])
        if isinstance(sv, list):
            sv = sv[-1]
        sv_arr = np.asarray(sv, dtype=np.float64)
        return sv_arr, base_val
    except Exception:  # noqa: BLE001
        dm = xgb.DMatrix(X, feature_names=feature_names)
        contribs = model.get_booster().predict(dm, pred_contribs=True)
        return contribs[:, :-1].astype(np.float64), float(contribs[0, -1])


@lru_cache(maxsize=2)
def _cached_population_shap(model_stamp: str, max_rows: int) -> Dict[str, Any]:
    verified = load_verified_model(diagnostic_log=False)
    model = verified["model"]
    feature_names: List[str] = verified["feature_names"]

    bundle = joblib.load(PREPROCESSED_SPLITS_CACHE_PATH)
    X_train: np.ndarray = bundle["X_train"]
    y_train: np.ndarray = bundle["y_train"]

    # Stratified sample from Training data only (never touch 30% test set for importance!)
    rng = np.random.default_rng(42)
    n_tot = len(y_train)
    n_take = min(max_rows, n_tot)
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    # Preserve realistic representation with guaranteed positive coverage for clear SHAP summary plots
    n_pos = min(len(pos_idx), max(100, n_take // 4))
    n_neg = min(len(neg_idx), n_take - n_pos)
    chosen = np.concatenate([
        rng.choice(pos_idx, size=n_pos, replace=False),
        rng.choice(neg_idx, size=n_neg, replace=False),
    ])
    rng.shuffle(chosen)

    X_sample = X_train[chosen]
    shap_vals, base_val = _compute_shap_matrix(model, X_sample, feature_names, model_stamp)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)
    order = np.argsort(mean_abs)[::-1]

    rows = []
    for rank_i, f_idx in enumerate(order, start=1):
        fname = feature_names[f_idx]
        desc = describe_feature(fname)
        s_val = float(mean_signed[f_idx])
        rows.append(
            {
                "rank": rank_i,
                "feature": fname,
                "description": desc["full_name"],
                "system": desc["system"],
                "mean_abs_shap": round(float(mean_abs[f_idx]), 5),
                "mean_signed_shap": round(s_val, 5),
                "direction": "Increases Risk (+)" if s_val > 0.002 else ("Decreases Risk (-)" if s_val < -0.002 else "Bidirectional"),
            }
        )

    return {
        "method": f"SHAP TreeExplainer (stratified n={len(X_sample):,} training observations; held-out test untouched)",
        "base_value": base_val,
        "sample_rows": int(len(X_sample)),
        "feature_names": feature_names,
        "X_sample": X_sample,
        "shap_values": shap_vals,
        "ranking_df": pd.DataFrame(rows),
    }


def compute_population_shap_importance(max_rows: int = 1200) -> Dict[str, Any]:
    """Return dynamic population-level Top-10+ SHAP importance & beeswarm matrix."""
    verified = load_verified_model(diagnostic_log=False)
    stamp = str(verified["model_metadata"].get("trained_at", "current"))
    return _cached_population_shap(stamp, max_rows)


def compute_patient_shap(
    pred_res: Dict[str, Any],
    target_hour: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute exact per-hour SHAP contributions for a single patient using verified model & preprocessor."""
    verified = load_verified_model(diagnostic_log=False)
    model = verified["model"]
    preprocessor = verified["preprocessor"]
    feature_names: List[str] = verified["feature_names"]
    stamp = str(verified["model_metadata"].get("trained_at", "current"))

    df_patient: pd.DataFrame = pred_res["patient_df"]
    pred_df: pd.DataFrame = pred_res["predictions_df"]
    hours = pred_df["Hour"].to_numpy(dtype=int)
    probs = pred_df["PredictedProbability"].to_numpy(dtype=float)

    X_patient, _, _ = preprocessor.transform(df_patient)
    if list(preprocessor.feature_names) != feature_names:
        idx_map = [preprocessor.feature_names.index(f) for f in feature_names]
        X_patient = X_patient[:, idx_map]

    shap_mat, base_val = _compute_shap_matrix(model, X_patient, feature_names, stamp)

    if target_hour is None or target_hour not in set(hours.tolist()):
        row_pos = int(np.argmax(probs))
    else:
        row_pos = int(np.where(hours == int(target_hour))[0][0])

    sel_hour = int(hours[row_pos])
    sel_prob = float(probs[row_pos])
    hour_shap = shap_mat[row_pos]

    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    mean_signed = np.mean(shap_mat, axis=0)
    order = np.argsort(mean_abs)[::-1]

    rows: List[Dict[str, Any]] = []
    for rank_i, f_idx in enumerate(order, start=1):
        fname = feature_names[f_idx]
        desc = describe_feature(fname)

        if fname.endswith("_isna"):
            base_var = fname[:-5]
            raw_obs = df_patient[base_var] if base_var in df_patient.columns else pd.Series(dtype=float)
            cur_val = "Missing" if pd.isna(raw_obs.iloc[row_pos]) else f"Observed ({raw_obs.iloc[row_pos]:.2f})"
            trend_dir = "Indicator"
        elif fname in df_patient.columns:
            raw_s = df_patient[fname].dropna()
            if pd.isna(df_patient[fname].iloc[row_pos]):
                cur_val = "Imputed (unobserved at hr)"
            else:
                cur_val = f"{float(df_patient[fname].iloc[row_pos]):.2f}"
            if len(raw_s) >= 2:
                diff = float(raw_s.iloc[-1] - raw_s.iloc[0])
                trend_dir = "Increasing" if diff > 1e-4 else ("Decreasing" if diff < -1e-4 else "Stable")
            elif len(raw_s) == 1:
                trend_dir = "Single Obs"
            else:
                trend_dir = "Not Measured"
        else:
            cur_val = f"{X_patient[row_pos, f_idx]:.2f} (z)"
            trend_dir = "N/A"

        at_hr_val = float(hour_shap[f_idx])
        m_sig = float(mean_signed[f_idx])
        rows.append(
            {
                "rank": rank_i,
                "feature": fname,
                "description": desc["full_name"],
                "system": desc["system"],
                "mean_abs_shap": round(float(mean_abs[f_idx]), 5),
                "mean_signed_shap": round(m_sig, 5),
                "hour_shap": round(at_hr_val, 5),
                "direction": "Increases Prob (+)" if at_hr_val > 0 else ("Decreases Prob (-)" if at_hr_val < 0 else "Neutral"),
                "patient_value_at_hour": cur_val,
                "trend": trend_dir,
            }
        )

    ranking_df = pd.DataFrame(rows)
    return {
        "patient_id": pred_res["patient_id"],
        "method": "SHAP TreeExplainer (model feature contribution — not clinical causation)",
        "base_value": base_val,
        "selected_hour": sel_hour,
        "selected_row_idx": row_pos,
        "selected_hour_probability": sel_prob,
        "hours": hours,
        "feature_names": feature_names,
        "shap_matrix": shap_mat,
        "selected_hour_shap": hour_shap,
        "ranking_df": ranking_df,
    }
