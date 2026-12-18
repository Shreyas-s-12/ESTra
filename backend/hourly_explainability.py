"""Hourly prediction explainability, raw-vs-preprocessed tracking, and hour-to-hour SHAP delta engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.clinical_trends import (
    PRIORITY_TREND_VARIABLES,
    compute_variable_trends,
    describe_feature,
)
from backend.explainability import compute_patient_shap
from backend.organ_system_analysis import ORGAN_SYSTEM_DEFINITIONS
from backend.xgboost_model import load_verified_model
from config import CLINICAL_COLUMNS, TARGET_COLUMN

# Required hourly explainability clinical columns (filtered dynamically by dataset availability)
HOURLY_EXPLAIN_CLINICAL_COLS: List[str] = [
    "HR", "MAP", "SBP", "DBP", "O2Sat", "Temp", "Resp",
    "Lactate", "WBC", "Creatinine", "Bilirubin_total",
]

# Extended clinical change comparison variables
CHANGE_ANALYSIS_VARIABLES: List[str] = [
    "HR", "MAP", "SBP", "DBP", "O2Sat", "Temp", "Resp",
    "Lactate", "WBC", "Creatinine", "Bilirubin_total", "BUN", "Platelets", "Glucose",
]

CHANGE_TOLERANCES: Dict[str, float] = {
    "HR": 0.5,
    "MAP": 0.5,
    "SBP": 0.5,
    "DBP": 0.5,
    "O2Sat": 0.2,
    "Temp": 0.05,
    "Resp": 0.5,
    "Lactate": 0.05,
    "WBC": 0.1,
    "Creatinine": 0.05,
    "Bilirubin_total": 0.05,
    "BUN": 0.5,
    "Platelets": 1.0,
    "Glucose": 1.0,
}

VARIABLE_UNITS: Dict[str, str] = {
    "HR": "bpm",
    "MAP": "mmHg",
    "SBP": "mmHg",
    "DBP": "mmHg",
    "O2Sat": "%",
    "Temp": "°C",
    "Resp": "breaths/min",
    "Lactate": "mmol/L",
    "WBC": "10^3/uL",
    "Creatinine": "mg/dL",
    "Bilirubin_total": "mg/dL",
    "BUN": "mg/dL",
    "Platelets": "10^3/uL",
    "Glucose": "mg/dL",
}


def _reconstruct_model_inputs(
    df_patient: pd.DataFrame,
    preprocessor: Any,
    feature_names: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (raw_display_df, imputed_unscaled_df, was_imputed_mask_df) aligned row-by-row."""
    sort_cols = ["Hour"] if "Hour" in df_patient.columns else ["ICULOS"]
    work = df_patient.sort_values(sort_cols, kind="mergesort").reset_index(drop=True).copy()
    clin_cols = list(getattr(preprocessor, "clinical_columns", CLINICAL_COLUMNS))
    base_cols = [c for c in clin_cols if c in work.columns]

    raw_sub = work[base_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    was_missing_raw = raw_sub.isna()

    # Exact causal patient-only forward fill followed by train-fitted imputer
    strat = getattr(preprocessor, "imputation_strategy", "patient_ffill_then_median")
    ffilled = raw_sub.ffill() if strat == "patient_ffill_then_median" else raw_sub.copy()
    if getattr(preprocessor, "imputer", None) is not None:
        imputed_arr = preprocessor.imputer.transform(ffilled.to_numpy(dtype=np.float64)).astype(np.float32)
    else:
        imputed_arr = ffilled.fillna(0.0).to_numpy(dtype=np.float32)

    imputed_unscaled_df = work[["PatientID", "Hour"]].copy() if "PatientID" in work.columns else pd.DataFrame({"Hour": work["Hour"]})
    if TARGET_COLUMN in work.columns:
        imputed_unscaled_df[TARGET_COLUMN] = work[TARGET_COLUMN]
    for idx, col in enumerate(base_cols):
        imputed_unscaled_df[col] = np.round(imputed_arr[:, idx].astype(float), 4)

    mask_df = pd.DataFrame(index=work.index)
    for col in base_cols:
        mask_df[col] = was_missing_raw[col].to_numpy(dtype=bool)

    return work, imputed_unscaled_df, mask_df


def build_hourly_explainability_bundle(
    pred_res: Dict[str, Any],
    patient_shap: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build complete hourly explainability tables, raw vs model-ready views, and SHAP matrices."""
    verified = load_verified_model(diagnostic_log=False)
    preprocessor = verified["preprocessor"]
    feature_names: List[str] = verified["feature_names"]
    pat_shap = patient_shap if patient_shap is not None else compute_patient_shap(pred_res)

    raw_df, imputed_df, imputed_mask_df = _reconstruct_model_inputs(
        pred_res["patient_df"], preprocessor, feature_names
    )
    X_scaled, _, _ = preprocessor.transform(raw_df)
    if list(preprocessor.feature_names) != feature_names:
        idx_map = [preprocessor.feature_names.index(f) for f in feature_names]
        X_scaled = X_scaled[:, idx_map]

    pred_df: pd.DataFrame = pred_res["predictions_df"].sort_values("Hour").reset_index(drop=True)
    hours = pred_df["Hour"].to_numpy(dtype=int)
    probs = pred_df["PredictedProbability"].to_numpy(dtype=float)
    preds = pred_df["PredictedClass"].to_numpy(dtype=int)

    prev_probs = np.concatenate([[np.nan], probs[:-1]]) if len(probs) > 0 else np.array([])
    prob_changes = probs - prev_probs
    prev_hours = np.concatenate([[np.nan], hours[:-1]]) if len(hours) > 0 else np.array([])
    hour_gaps = hours - prev_hours

    # Build Hourly Prediction Explainability Table (Table B)
    table_b = pd.DataFrame()
    table_b["Patient ID"] = pred_df["PatientID"].astype(str)
    table_b["ICU Hour"] = hours
    if "ActualSepsisLabel" in pred_df.columns:
        table_b["Actual SepsisLabel"] = pred_df["ActualSepsisLabel"].astype(int)
    table_b["Predicted Sepsis Probability"] = np.round(probs, 4)
    table_b["Predicted Class"] = preds
    table_b["Previous Hour Probability"] = np.round(prev_probs, 4)
    table_b["Probability Change"] = np.round(prob_changes, 4)
    table_b["Hour Gap"] = hour_gaps

    for col in HOURLY_EXPLAIN_CLINICAL_COLS:
        if col in raw_df.columns:
            col_lbl = {
                "HR": "Heart Rate (HR)",
                "Temp": "Temperature",
                "Resp": "Respiratory Rate",
            }.get(col, col)
            table_b[col_lbl] = pd.to_numeric(raw_df[col], errors="coerce").round(3)

    # Raw table A: PatientID, Hour, all available clinical columns, SepsisLabel
    raw_cols = ["PatientID", "Hour"] + [c for c in CLINICAL_COLUMNS if c in raw_df.columns]
    if TARGET_COLUMN in raw_df.columns:
        raw_cols.append(TARGET_COLUMN)
    table_a_raw = raw_df[raw_cols].copy()

    # Preprocessed model-ready display table (matches Table A columns, showing imputed values)
    prep_cols = [c for c in raw_cols if c in imputed_df.columns]
    table_a_prep = imputed_df[prep_cols].copy()

    shap_mat: np.ndarray = pat_shap["shap_matrix"]
    base_val: float = float(pat_shap["base_value"])

    return {
        "patient_id": str(pred_res["patient_id"]),
        "dataset": str(pred_res["dataset"]),
        "threshold": float(pred_res["threshold"]),
        "hours": hours,
        "probs": probs,
        "preds": preds,
        "raw_df": raw_df,
        "imputed_df": imputed_df,
        "imputed_mask_df": imputed_mask_df,
        "X_scaled": X_scaled,
        "feature_names": feature_names,
        "shap_matrix": shap_mat,
        "base_value": base_val,
        "table_a_raw": table_a_raw,
        "table_a_preprocessed": table_a_prep,
        "table_b_explain": table_b,
        "patient_shap": pat_shap,
        "pred_res": pred_res,
    }


def _fmt_val(v: Optional[float]) -> str:
    if v is None or not np.isfinite(float(v)):
        return "Unavailable"
    fv = float(v)
    return f"{fv:.0f}" if abs(fv) >= 20 and abs(fv - round(fv)) < 0.05 else f"{fv:.2f}".rstrip("0").rstrip(".")


def explain_hour_detail(
    bundle: Dict[str, Any],
    target_hour: int,
    top_n: int = 5,
) -> Dict[str, Any]:
    """Compute complete clinical + SHAP + delta-SHAP explainability for a single selected ICU hour."""
    hours: np.ndarray = bundle["hours"]
    matches = np.where(hours == int(target_hour))[0]
    row_idx = int(matches[0]) if len(matches) > 0 else int(np.argmax(bundle["probs"]))

    cur_hr = int(hours[row_idx])
    has_prev = row_idx > 0
    prev_idx = row_idx - 1 if has_prev else None
    prev_hr = int(hours[prev_idx]) if prev_idx is not None else None
    hour_gap = (cur_hr - prev_hr) if prev_hr is not None else None

    raw_df: pd.DataFrame = bundle["raw_df"]
    imp_df: pd.DataFrame = bundle["imputed_df"]
    mask_df: pd.DataFrame = bundle["imputed_mask_df"]
    thresh = float(bundle["threshold"])

    cur_prob = float(bundle["probs"][row_idx])
    cur_pred = int(bundle["preds"][row_idx])
    prev_prob = float(bundle["probs"][prev_idx]) if prev_idx is not None else None
    prob_delta = (cur_prob - prev_prob) if prev_prob is not None else None
    pct_pt_delta = (prob_delta * 100.0) if prob_delta is not None else None

    act_lbl = (
        int(raw_df[TARGET_COLUMN].iloc[row_idx])
        if TARGET_COLUMN in raw_df.columns and pd.notna(raw_df[TARGET_COLUMN].iloc[row_idx])
        else None
    )

    if prev_prob is None:
        thresh_status = (
            f"First available observation (Predicted {'Positive' if cur_pred == 1 else 'Negative'} vs threshold {thresh:.2f})"
        )
    elif prev_prob < thresh <= cur_prob:
        thresh_status = f"Crossed ABOVE threshold ({thresh:.2f})"
    elif prev_prob >= thresh > cur_prob:
        thresh_status = f"Crossed BELOW threshold ({thresh:.2f})"
    elif cur_prob >= thresh:
        thresh_status = f"Remained ABOVE threshold ({thresh:.2f})"
    else:
        thresh_status = f"Remained BELOW threshold ({thresh:.2f})"

    # 1. Raw Clinical Observation Change Analysis (Section 2)
    change_rows: List[Dict[str, Any]] = []
    increased_vars: List[str] = []
    decreased_vars: List[str] = []
    unchanged_vars: List[str] = []
    unavailable_vars: List[str] = []

    vars_check = [v for v in CHANGE_ANALYSIS_VARIABLES if v in raw_df.columns]
    for var in vars_check:
        cur_raw = raw_df[var].iloc[row_idx]
        cur_ok = pd.notna(cur_raw)
        cur_f = float(cur_raw) if cur_ok else None
        cur_imp_flag = bool(mask_df[var].iloc[row_idx]) if var in mask_df.columns else False

        if not has_prev:
            prev_f = None
            prev_ok = False
        else:
            prev_raw = raw_df[var].iloc[prev_idx]
            prev_ok = pd.notna(prev_raw)
            prev_f = float(prev_raw) if prev_ok else None

        unit = VARIABLE_UNITS.get(var, "")
        unit_s = f" {unit}" if unit else ""

        if cur_ok and prev_ok:
            diff = cur_f - prev_f
            pct = (100.0 * diff / abs(prev_f)) if abs(prev_f) > 1e-6 else None
            tol = CHANGE_TOLERANCES.get(var, 0.05)
            if diff > tol:
                direction = "Increased"
                increased_vars.append(f"{var} ({diff:+.2f}{unit_s}: {_fmt_val(prev_f)} -> {_fmt_val(cur_f)})")
            elif diff < -tol:
                direction = "Decreased"
                decreased_vars.append(f"{var} ({diff:+.2f}{unit_s}: {_fmt_val(prev_f)} -> {_fmt_val(cur_f)})")
            else:
                direction = "Unchanged"
                unchanged_vars.append(f"{var} ({_fmt_val(cur_f)}{unit_s})")
            missing_status = "Observed at both hours"
            chg_str = f"{diff:+.2f}"
            pct_str = f"{pct:+.1f}%" if pct is not None else "N/A"
        else:
            direction = "Unavailable"
            chg_str = "Unavailable"
            pct_str = "Unavailable"
            if not has_prev:
                missing_status = "First hour (no prior observation)" if cur_ok else "Not measured at first hour"
            elif not cur_ok and not prev_ok:
                missing_status = "Not measured at either hour"
                unavailable_vars.append(var)
            elif not cur_ok:
                missing_status = "Missing at current hour"
                unavailable_vars.append(f"{var} (missing at Hr {cur_hr})")
            else:
                missing_status = "Missing at previous hour"
                unavailable_vars.append(f"{var} (missing at Hr {prev_hr})")

        change_rows.append(
            {
                "Variable": var,
                "Unit": unit or "--",
                "Previous Hour": _fmt_val(prev_f) if has_prev else "N/A",
                "Current Hour": _fmt_val(cur_f),
                "Change": chg_str,
                "% Change": pct_str,
                "Direction": direction,
                "Missing Status": missing_status,
                "Model Input (Imputed)": f"{float(imp_df[var].iloc[row_idx]):.2f}" + (" [Imputed]" if cur_imp_flag else " [Observed]") if var in imp_df.columns else "N/A",
            }
        )

    raw_change_df = pd.DataFrame(change_rows)

    # 2. SHAP Breakdown at Selected Hour & Hour-to-Hour Delta SHAP (Sections 4 & 5)
    feat_names: List[str] = bundle["feature_names"]
    shap_mat: np.ndarray = bundle["shap_matrix"]
    X_scaled: np.ndarray = bundle["X_scaled"]
    base_val: float = bundle["base_value"]

    cur_shap = shap_mat[row_idx]
    cur_margin = float(base_val + np.sum(cur_shap))
    prev_shap = shap_mat[prev_idx] if prev_idx is not None else None
    prev_margin = float(base_val + np.sum(prev_shap)) if prev_shap is not None else None
    delta_shap = (cur_shap - prev_shap) if prev_shap is not None else np.zeros_like(cur_shap)
    delta_margin = (cur_margin - prev_margin) if prev_margin is not None else 0.0

    # Exact proportional mapping from delta log-odds to delta probability when margin changed
    if prob_delta is not None and abs(delta_margin) > 1e-8:
        scale_pp = (prob_delta * 100.0) / delta_margin
    else:
        scale_pp = 0.0

    shap_rows: List[Dict[str, Any]] = []
    for f_i, fname in enumerate(feat_names):
        desc = describe_feature(fname)
        sv = float(cur_shap[f_i])
        dsv = float(delta_shap[f_i]) if prev_shap is not None else 0.0

        # Readable model input value + raw status
        if fname.endswith("_isna"):
            bvar = fname[:-5]
            is_miss = bool(mask_df[bvar].iloc[row_idx]) if bvar in mask_df.columns else True
            model_val_str = f"{'1 (Missing)' if is_miss else '0 (Observed)'}"
            raw_stat = "Missing at hour" if is_miss else "Observed at hour"
        elif fname in imp_df.columns:
            mval = float(imp_df[fname].iloc[row_idx])
            is_imp = bool(mask_df[fname].iloc[row_idx]) if fname in mask_df.columns else False
            model_val_str = f"{mval:.3f} (z={X_scaled[row_idx, f_i]:+.2f})"
            raw_stat = "Imputed (ffill/median)" if is_imp else "Observed raw"
        else:
            model_val_str = f"z={X_scaled[row_idx, f_i]:+.2f}"
            raw_stat = "Derived/Metadata"

        direction = (
            "Pushes Towards Sepsis (+)"
            if sv > 1e-6
            else ("Pushes Away From Sepsis (-)" if sv < -1e-6 else "Neutral (0)")
        )
        shap_rows.append(
            {
                "Feature": fname,
                "Description": desc["full_name"],
                "Model Input Value": model_val_str,
                "Raw Data Status": raw_stat,
                "SHAP Contribution (Log-Odds)": round(sv, 5),
                "Direction": direction,
                "Prev Hour SHAP": round(float(prev_shap[f_i]), 5) if prev_shap is not None else None,
                "SHAP Change (Δ Log-Odds)": round(dsv, 5) if prev_shap is not None else None,
                "Approx Prob Shift (pp)": round(dsv * scale_pp, 2) if prev_shap is not None else None,
                "_abs_shap": abs(sv),
                "_abs_delta": abs(dsv),
            }
        )

    shap_all_df = pd.DataFrame(shap_rows)
    shap_ranked = shap_all_df.sort_values("_abs_shap", ascending=False).reset_index(drop=True)
    shap_pos_df = (
        shap_all_df[shap_all_df["SHAP Contribution (Log-Odds)"] > 0]
        .sort_values("SHAP Contribution (Log-Odds)", ascending=False)
        .reset_index(drop=True)
    )
    shap_neg_df = (
        shap_all_df[shap_all_df["SHAP Contribution (Log-Odds)"] < 0]
        .sort_values("SHAP Contribution (Log-Odds)", ascending=True)
        .reset_index(drop=True)
    )

    drop_helper = ["_abs_shap", "_abs_delta"]
    shap_top5_df = shap_ranked.head(5).drop(columns=drop_helper)
    shap_top10_df = shap_ranked.head(10).drop(columns=drop_helper)
    shap_topn_df = shap_ranked.head(max(1, int(top_n))).drop(columns=drop_helper)

    if prev_shap is not None:
        delta_ranked = shap_all_df.sort_values("_abs_delta", ascending=False).drop(columns=drop_helper).reset_index(drop=True)
        shap_inc_feats = [
            f"{r['Feature']} ({r['SHAP Change (Δ Log-Odds)']:+.3f})"
            for _, r in delta_ranked[delta_ranked["SHAP Change (Δ Log-Odds)"] > 0.01].head(5).iterrows()
        ]
        shap_dec_feats = [
            f"{r['Feature']} ({r['SHAP Change (Δ Log-Odds)']:+.3f})"
            for _, r in delta_ranked[delta_ranked["SHAP Change (Δ Log-Odds)"] < -0.01].head(5).iterrows()
        ]
    else:
        delta_ranked = pd.DataFrame()
        shap_inc_feats, shap_dec_feats = [], []

    # 3. Model Probability Change Explanation (Section 3)
    top_pos_names = [
        f"{r['Feature']} ({r['SHAP Contribution (Log-Odds)']:+.3f})"
        for _, r in shap_pos_df.head(3).iterrows()
    ]
    top_neg_names = [
        f"{r['Feature']} ({r['SHAP Contribution (Log-Odds)']:+.3f})"
        for _, r in shap_neg_df.head(3).iterrows()
    ]

    if not has_prev:
        prob_expl_text = (
            f"At ICU Hour {cur_hr} (the patient's first recorded observation), the model estimated a sepsis probability of "
            f"{cur_prob * 100:.1f}% ({cur_prob:.4f}; class={cur_pred} vs threshold {thresh:.2f}). "
            f"The strongest features pushing toward the positive class were {', '.join(top_pos_names) or 'none'}."
        )
    else:
        gap_note = (
            f" (Note: {hour_gap}-hour gap between Hour {prev_hr} and Hour {cur_hr}; these observations are NOT 1 hour apart.)"
            if hour_gap and hour_gap > 1
            else ""
        )
        p_dir = "increased" if prob_delta > 0.005 else ("decreased" if prob_delta < -0.005 else "remained nearly unchanged")
        clin_summary_bits = []
        if increased_vars:
            clin_summary_bits.append(f"increased: {', '.join(increased_vars[:3])}")
        if decreased_vars:
            clin_summary_bits.append(f"decreased: {', '.join(decreased_vars[:3])}")
        clin_clause = (
            f"During this interval, measured variables showed {'; '.join(clin_summary_bits)}."
            if clin_summary_bits
            else "No tracked raw clinical variables showed a notable change between these two observations."
        )
        prob_expl_text = (
            f"Between Hour {prev_hr} and Hour {cur_hr}, the model-estimated probability {p_dir} from "
            f"{prev_prob * 100:.1f}% ({prev_prob:.4f}) to {cur_prob * 100:.1f}% ({cur_prob:.4f}) "
            f"({prob_delta:+.4f}, or {pct_pt_delta:+.1f} percentage points; {thresh_status}).{gap_note} "
            f"{clin_clause} Model SHAP contributions below indicate which inputs contributed most to the change "
            f"(the largest raw vital-sign shift does not automatically mean the largest model score change)."
        )

    # 4. "Why did the model's prediction change?" (Section 5 — Central Feature!)
    if not has_prev:
        why_changed_text = (
            f"Hour {cur_hr} is the first recorded observation for {bundle['patient_id']}, so there is no previous hour for comparison. "
            f"Relative to the model training baseline (log-odds {base_val:+.3f}), this hour moved to log-odds {cur_margin:+.3f} "
            f"(probability {cur_prob * 100:.1f}%). Top positive-class contributors: {', '.join(top_pos_names) or 'none'}; "
            f"top negative-class contributors: {', '.join(top_neg_names) or 'none'}."
        )
    else:
        gap_phrase = f"over a {hour_gap}-hour interval " if hour_gap and hour_gap > 1 else ""
        top_delta_feats = [
            f"{r['Feature']} (ΔSHAP {r['SHAP Change (Δ Log-Odds)']:+.3f})"
            for _, r in delta_ranked.head(4).iterrows()
        ]
        abs_p_delta = abs(prob_delta)
        if abs_p_delta < 0.02:
            if increased_vars or decreased_vars:
                why_changed_text = (
                    f"Between Hour {prev_hr} and Hour {cur_hr} {gap_phrase}, no substantial probability change occurred "
                    f"({prev_prob * 100:.1f}% to {cur_prob * 100:.1f}%, {pct_pt_delta:+.1f} percentage points). "
                    f"Although some raw clinical measurements changed ({'; '.join((increased_vars + decreased_vars)[:3])}), "
                    f"the model's overall SHAP contributions shifted only slightly or offset one another "
                    f"(largest ΔSHAP terms: {', '.join(top_delta_feats)}). "
                    f"This distinction shows that raw bedside changes do not always produce large XGBoost probability swings."
                )
            else:
                why_changed_text = (
                    f"Between Hour {prev_hr} and Hour {cur_hr} {gap_phrase}, no substantial probability change occurred "
                    f"({prev_prob * 100:.1f}% to {cur_prob * 100:.1f}%, {pct_pt_delta:+.1f} percentage points), and measured clinical variables stayed largely stable or unmeasured."
                )
        else:
            p_word = "increased" if prob_delta > 0 else "decreased"
            v_clauses = []
            if increased_vars:
                v_clauses.append("increased in " + ", ".join(increased_vars[:3]))
            if decreased_vars:
                v_clauses.append("decreased in " + ", ".join(decreased_vars[:3]))
            clin_part = (
                "Measured clinical changes included " + "; ".join(v_clauses) + ". "
                if v_clauses
                else "Direct raw clinical measurements did not shift markedly (notice missingness indicators or carried-forward time context below). "
            )
            why_changed_text = (
                f"Between Hour {prev_hr} and Hour {cur_hr} {gap_phrase}, the model-estimated sepsis probability {p_word} by "
                f"{abs(pct_pt_delta):.1f} percentage points ({prev_prob * 100:.1f}% -> {cur_prob * 100:.1f}%; margin {prev_margin:+.3f} -> {cur_margin:+.3f}). "
                f"{clin_part}"
                f"SHAP delta analysis indicates that {', '.join(top_delta_feats)} contributed most to the difference in the model's output. "
                f"(SHAP increases: {', '.join(shap_inc_feats[:3]) or 'none'}; SHAP decreases: {', '.join(shap_dec_feats[:3]) or 'none'}). "
                f"Note: SHAP contributions are expressed in XGBoost positive-class log-odds margin space and describe model attribution, not clinical causation."
            )

    # 5. Deterministic Conditional Automatic Summary (Section 12)
    act_str = str(act_lbl) if act_lbl is not None else "Unavailable"
    miss_note = (
        f"Unmeasured raw variables in this comparison: {', '.join(unavailable_vars[:5])}."
        if unavailable_vars
        else "All tracked core variables in this comparison had recorded observations."
    )
    if has_prev:
        p_comp = "increased" if prob_delta > 0.005 else ("decreased" if prob_delta < -0.005 else "stayed similar")
        auto_summary = (
            f"At Hour {cur_hr}, the model-estimated probability {p_comp} compared with Hour {prev_hr} "
            f"({prev_prob * 100:.1f}% -> {cur_prob * 100:.1f}%; {thresh_status}). "
            f"Observed changes: {('; '.join((increased_vars + decreased_vars)[:4])) or 'no large raw vital/lab shifts'}. "
            f"The strongest positive-class SHAP contributions at Hour {cur_hr} came from {', '.join(top_pos_names) or 'none'} "
            f"(negative-class counterweights: {', '.join(top_neg_names) or 'none'}). "
            f"The actual retrospective SepsisLabel at Hour {cur_hr} is {act_str} (predicted class = {cur_pred}). {miss_note}"
        )
    else:
        auto_summary = (
            f"At Hour {cur_hr} (initial observation), predicted probability is {cur_prob * 100:.1f}% (predicted class = {cur_pred}). "
            f"Strongest positive-class SHAP features: {', '.join(top_pos_names) or 'none'}. Actual SepsisLabel is {act_str}. {miss_note}"
        )

    # 6. Organ System Previous-Hour Comparison Summary (Section 11)
    organ_hour_comp = compute_organ_hour_comparison(bundle, row_idx, prev_idx, cur_shap, prev_shap)

    return {
        "row_idx": row_idx,
        "hour": cur_hr,
        "prev_hour": prev_hr,
        "hour_gap": hour_gap,
        "prob_change_info": {
            "current_prob": cur_prob,
            "prev_prob": prev_prob,
            "abs_change": prob_delta,
            "pct_point_change": pct_pt_delta,
            "predicted_class": cur_pred,
            "actual_label": act_lbl,
            "threshold": thresh,
            "threshold_status": thresh_status,
            "cur_margin": cur_margin,
            "prev_margin": prev_margin,
            "delta_margin": delta_margin,
            "base_value": base_val,
        },
        "raw_change_df": raw_change_df,
        "increased_vars": increased_vars,
        "decreased_vars": decreased_vars,
        "unchanged_vars": unchanged_vars,
        "unavailable_vars": unavailable_vars,
        "shap_all_df": shap_all_df.drop(columns=drop_helper),
        "shap_pos_df": shap_pos_df.drop(columns=drop_helper),
        "shap_neg_df": shap_neg_df.drop(columns=drop_helper),
        "shap_top5_df": shap_top5_df,
        "shap_top10_df": shap_top10_df,
        "shap_topn_df": shap_topn_df,
        "delta_shap_df": delta_ranked,
        "shap_inc_feats": shap_inc_feats,
        "shap_dec_feats": shap_dec_feats,
        "prob_explanation_text": prob_expl_text,
        "why_changed_text": why_changed_text,
        "auto_summary_text": auto_summary,
        "organ_hour_comparison": organ_hour_comp,
    }


def compute_organ_hour_comparison(
    bundle: Dict[str, Any],
    row_idx: int,
    prev_idx: Optional[int],
    cur_shap: np.ndarray,
    prev_shap: Optional[np.ndarray],
) -> Dict[str, str]:
    """Build previous-hour clinical + SHAP delta notes per physiological system (Section 11)."""
    raw_df: pd.DataFrame = bundle["raw_df"]
    feat_names: List[str] = bundle["feature_names"]
    cur_hr = int(bundle["hours"][row_idx])
    prev_hr = int(bundle["hours"][prev_idx]) if prev_idx is not None else None
    out: Dict[str, str] = {}

    for sys_name, spec in ORGAN_SYSTEM_DEFINITIONS.items():
        var_changes: List[str] = []
        shap_sum_cur = 0.0
        shap_sum_prev = 0.0
        for v in spec["variables"]:
            for fname in (v, f"{v}_isna"):
                if fname in feat_names:
                    fi = feat_names.index(fname)
                    shap_sum_cur += float(cur_shap[fi])
                    if prev_shap is not None:
                        shap_sum_prev += float(prev_shap[fi])
            if prev_idx is not None and v in raw_df.columns:
                c_v, p_v = raw_df[v].iloc[row_idx], raw_df[v].iloc[prev_idx]
                if pd.notna(c_v) and pd.notna(p_v):
                    dv = float(c_v) - float(p_v)
                    if abs(dv) >= CHANGE_TOLERANCES.get(v, 0.05):
                        var_changes.append(f"{v} {dv:+.2f}")

        if prev_idx is None:
            out[sys_name] = f"Hr {cur_hr} (initial obs): System net SHAP={shap_sum_cur:+.3f}"
        else:
            d_sh = shap_sum_cur - shap_sum_prev
            chg_txt = ", ".join(var_changes) if var_changes else "no measured raw shift"
            out[sys_name] = f"Vs Hr {prev_hr}: {chg_txt} | System ΔSHAP={d_sh:+.3f}"
    return out


def analyze_last_12_hours_explainability(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Comprehensive retrospective explainability over the patient's last 12 observed hours (Section 9)."""
    hours: np.ndarray = bundle["hours"]
    n_tot = len(hours)
    start_idx = max(0, n_tot - 12)
    win_indices = list(range(start_idx, n_tot))
    raw_df: pd.DataFrame = bundle["raw_df"]
    probs: np.ndarray = bundle["probs"]
    shap_mat: np.ndarray = bundle["shap_matrix"]
    feat_names: List[str] = bundle["feature_names"]

    rows: List[Dict[str, Any]] = []
    max_inc_val = -999.0
    max_inc_hr = int(hours[start_idx])
    max_inc_top_feats: List[str] = []

    for idx in win_indices:
        hr = int(hours[idx])
        p_cur = float(probs[idx])
        p_prev = float(probs[idx - 1]) if idx > 0 else np.nan
        p_diff = (p_cur - p_prev) if idx > 0 else np.nan

        sv = shap_mat[idx]
        top_ord = np.argsort(np.abs(sv))[::-1][:3]
        top_str = ", ".join(f"{feat_names[k]} ({sv[k]:+.3f})" for k in top_ord)

        if idx > start_idx and np.isfinite(p_diff) and p_diff > max_inc_val:
            max_inc_val = p_diff
            max_inc_hr = hr
            dsv = sv - shap_mat[idx - 1]
            d_ord = np.argsort(np.abs(dsv))[::-1][:3]
            max_inc_top_feats = [f"{feat_names[k]} ({dsv[k]:+.3f})" for k in d_ord]

        rec: Dict[str, Any] = {
            "Hour": hr,
            "Prob": round(p_cur, 4),
            "Prob Δ": round(float(p_diff), 4) if np.isfinite(p_diff) else np.nan,
        }
        if TARGET_COLUMN in raw_df.columns:
            rec["SepsisLabel"] = int(raw_df[TARGET_COLUMN].iloc[idx])

        for col in ("HR", "MAP", "SBP", "O2Sat", "Resp", "Temp", "Lactate", "WBC", "Creatinine"):
            if col in raw_df.columns:
                val = raw_df[col].iloc[idx]
                rec[col] = round(float(val), 2) if pd.notna(val) else np.nan
                if idx > 0 and pd.notna(val) and pd.notna(raw_df[col].iloc[idx - 1]):
                    rec[f"{col} Δ"] = round(float(val) - float(raw_df[col].iloc[idx - 1]), 2)
                else:
                    rec[f"{col} Δ"] = np.nan

        rec["Top SHAP Features"] = top_str
        rows.append(rec)

    win_df = raw_df.iloc[win_indices]
    trends = compute_variable_trends(win_df, CHANGE_ANALYSIS_VARIABLES)
    inc_l, dec_l, stable_l, fluc_l, miss_l = [], [], [], [], []
    for var in CHANGE_ANALYSIS_VARIABLES:
        t = trends.get(var)
        if not t:
            continue
        if not t["available"]:
            miss_l.append(var)
            continue
        if t["direction"] == "Increasing":
            inc_l.append(f"{var} ({t['initial']} -> {t['latest']} {t['unit']})")
        elif t["direction"] == "Decreasing":
            dec_l.append(f"{var} ({t['initial']} -> {t['latest']} {t['unit']})")
        elif t["direction"] == "Stable":
            stable_l.append(var)
        if t["std"] is not None and t["mean"] not in (None, 0) and abs(t["std"] / max(1e-6, abs(t["mean"]))) >= 0.08:
            fluc_l.append(f"{var} (SD={t['std']:.2f})")

    latest_sv = shap_mat[win_indices[-1]]
    latest_ord = np.argsort(np.abs(latest_sv))[::-1][:4]
    latest_feats = [f"{feat_names[k]} ({latest_sv[k]:+.3f})" for k in latest_ord]

    p0 = float(probs[win_indices[0]])
    p1 = float(probs[win_indices[-1]])
    p_word = "increased" if (p1 - p0) > 0.03 else ("decreased" if (p1 - p0) < -0.03 else "remained stable")

    summary_parts = [
        f"During the last {len(win_indices)} observed hours (Hours {int(hours[win_indices[0]])}–{int(hours[win_indices[-1]])}), "
        f"the model-estimated probability {p_word} from {p0 * 100:.1f}% to {p1 * 100:.1f}%.",
    ]
    if inc_l:
        summary_parts.append("Increased: " + ", ".join(inc_l[:4]) + ".")
    if dec_l:
        summary_parts.append("Decreased: " + ", ".join(dec_l[:4]) + ".")
    if stable_l:
        summary_parts.append("Remained relatively stable: " + ", ".join(stable_l[:4]) + ".")
    if fluc_l:
        summary_parts.append("Greatest fluctuations: " + ", ".join(fluc_l[:3]) + ".")
    if max_inc_val > -900:
        summary_parts.append(
            f"Largest hourly probability increase occurred at Hour {max_inc_hr} ({max_inc_val * 100:+.1f} percentage points), "
            f"driven mainly in SHAP margin space by {', '.join(max_inc_top_feats)}."
        )
    summary_parts.append(f"SHAP analysis indicates {', '.join(latest_feats)} contributed most to the latest hour prediction.")
    if miss_l:
        summary_parts.append("Missing across this 12-hour window: " + ", ".join(miss_l) + ".")
    summary_parts.append("Note: This is a retrospective analysis of observed hours, not a future 12-hour forecast.")

    return {
        "last_12_df": pd.DataFrame(rows),
        "increasing": inc_l,
        "decreasing": dec_l,
        "stable": stable_l,
        "fluctuating": fluc_l,
        "missing": miss_l,
        "largest_inc_hour": max_inc_hr if max_inc_val > -900 else None,
        "largest_inc_delta": round(float(max_inc_val), 4) if max_inc_val > -900 else None,
        "largest_inc_features": max_inc_top_feats,
        "latest_top_shap": latest_feats,
        "summary_text": " ".join(summary_parts),
    }
