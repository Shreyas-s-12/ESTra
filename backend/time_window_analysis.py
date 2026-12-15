"""12-hour historical clinical timeline analysis and research-oriented risk/uncertainty summary."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.clinical_trends import PRIORITY_TREND_VARIABLES, compute_variable_trends
from config import TARGET_COLUMN

PRIORITY_WINDOW_COLUMNS: List[str] = [
    "Hour",
    "HR", "MAP", "SBP", "DBP", "O2Sat", "Temp", "Resp", "Lactate", "WBC", "Creatinine",
    "PredictedProbability", "PredictedClass", "ActualSepsisLabel",
]


def analyze_12hour_window(
    pred_res: Dict[str, Any],
    window_mode: str = "last_12",
    custom_start_hour: Optional[int] = None,
) -> Dict[str, Any]:
    """Analyse a 12-hour historical clinical window (never claims future 12-hour forecasting)."""
    pat_df: pd.DataFrame = pred_res["patient_df"]
    pred_df: pd.DataFrame = pred_res["predictions_df"]
    merged = pat_df.merge(
        pred_df[["Hour", "PredictedProbability", "PredictedClass"] + (["ActualSepsisLabel"] if "ActualSepsisLabel" in pred_df.columns else [])],
        on="Hour",
        how="left",
    )

    hours = merged["Hour"].to_numpy(dtype=int)
    min_hr, max_hr = int(hours.min()), int(hours.max())
    window_note = ""

    if window_mode == "sepsis_onset":
        if "ActualSepsisLabel" in merged.columns and (merged["ActualSepsisLabel"] == 1).any():
            first_sep_hr = int(merged.loc[merged["ActualSepsisLabel"] == 1, "Hour"].iloc[0])
            end_hr = first_sep_hr
            start_hr = max(min_hr, end_hr - 11)
            window_note = f"Aligned 12-hour observed window ending at first SepsisLabel=1 (Hour {first_sep_hr})."
        else:
            end_hr = max_hr
            start_hr = max(min_hr, end_hr - 11)
            window_note = "No SepsisLabel=1 hour exists for this patient; showing last 12 observed hours instead."
    elif window_mode == "custom" and custom_start_hour is not None:
        start_hr = max(min_hr, min(int(custom_start_hour), max_hr))
        end_hr = min(max_hr, start_hr + 11)
        window_note = f"Custom historical 12-hour window (Hour {start_hr} to Hour {end_hr})."
    else:
        end_hr = max_hr
        start_hr = max(min_hr, end_hr - 11)
        window_note = f"Last {end_hr - start_hr + 1} observed ICU hours (Hour {start_hr} to Hour {end_hr})."

    win_df = merged[(merged["Hour"] >= start_hr) & (merged["Hour"] <= end_hr)].reset_index(drop=True)
    disp_cols = [c for c in PRIORITY_WINDOW_COLUMNS if c in win_df.columns]
    table_df = win_df[disp_cols].copy()

    # Round numerical columns neatly for tabular inspection
    for col in table_df.columns:
        if col not in ("Hour", "PredictedClass", "ActualSepsisLabel"):
            table_df[col] = pd.to_numeric(table_df[col], errors="coerce").round(3)

    trends = compute_variable_trends(win_df, PRIORITY_TREND_VARIABLES)

    increasing: List[str] = []
    decreasing: List[str] = []
    fluctuating: List[str] = []
    missing_vars: List[str] = []
    init_vals: Dict[str, Any] = {}
    final_vals: Dict[str, Any] = {}

    for var in PRIORITY_TREND_VARIABLES:
        t = trends.get(var)
        if not t:
            continue
        if not t["available"]:
            missing_vars.append(var)
            continue
        init_vals[var] = t["initial"]
        final_vals[var] = t["latest"]
        if t["direction"] == "Increasing":
            increasing.append(f"{var} ({t['initial']} -> {t['latest']})")
        elif t["direction"] == "Decreasing":
            decreasing.append(f"{var} ({t['initial']} -> {t['latest']})")
        if t["std"] is not None and t["mean"] not in (None, 0) and abs(t["std"] / max(1e-6, abs(t["mean"]))) >= 0.08:
            fluctuating.append(f"{var} (SD={t['std']:.2f}, range {t['min']}–{t['max']})")
        if t["missing_pct"] >= 50.0:
            missing_vars.append(f"{var} ({t['missing_pct']:.0f}% missing)")

    w_probs = win_df["PredictedProbability"].to_numpy(dtype=float)
    p_init = float(w_probs[0]) if len(w_probs) else 0.0
    p_final = float(w_probs[-1]) if len(w_probs) else 0.0
    p_delta = p_final - p_init
    p_dir = "Increasing" if p_delta > 0.04 else ("Decreasing" if p_delta < -0.04 else "Relatively Stable")

    if "ActualSepsisLabel" in win_df.columns:
        lbls = win_df["ActualSepsisLabel"].to_numpy(dtype=int)
        if (lbls == 1).all():
            lbl_change = "All hours in window are labeled SepsisLabel=1."
        elif (lbls == 0).all():
            lbl_change = "All hours in window are labeled SepsisLabel=0."
        else:
            pos_hrs = win_df.loc[win_df["ActualSepsisLabel"] == 1, "Hour"].tolist()
            lbl_change = f"SepsisLabel=1 transitions present inside window (positive at ICU hours {pos_hrs[0]}–{pos_hrs[-1]})."
    else:
        lbl_change = "Actual SepsisLabel not available in this record."

    # Build grounded narrative sentence
    clauses = [window_note]
    for v in ("HR", "MAP", "O2Sat", "Resp", "Temp"):
        t = trends.get(v)
        if t and t["available"]:
            if t["direction"] == "Stable":
                clauses.append(f"{t['full_name']} ({v}) remained relatively stable around {t['mean']:.1f} {t['unit']}.")
            elif t["n_available"] > 1:
                clauses.append(
                    f"{v} changed from {t['initial']} to {t['latest']} {t['unit']} ({t['abs_change']:+.2f})."
                )
    clauses.append(
        f"The hourly model-estimated probability changed from {p_init:.4f} (Hour {start_hr}) "
        f"to {p_final:.4f} (Hour {end_hr}) ({p_dir}). {lbl_change}"
    )
    clauses.append(
        "Historical Observation Note: This 12-hour analysis summarizes past/current observed ICU hours scored at each hour; "
        "it is NOT a separately trained 12-hour future deterioration forecast."
    )

    return {
        "window_mode": window_mode,
        "start_hour": int(start_hr),
        "end_hour": int(end_hr),
        "hours_in_window": int(len(win_df)),
        "window_note": window_note,
        "table_df": table_df,
        "trends": trends,
        "initial_measurements": init_vals,
        "final_measurements": final_vals,
        "increasing_variables": increasing,
        "decreasing_variables": decreasing,
        "fluctuating_variables": fluctuating,
        "missing_or_sparse_variables": missing_vars,
        "prob_start": round(p_init, 4),
        "prob_end": round(p_final, 4),
        "prob_delta": round(p_delta, 4),
        "prob_direction": p_dir,
        "label_change_note": lbl_change,
        "narrative": " ".join(clauses),
    }


def analyze_deterioration_and_risk(
    pred_res: Dict[str, Any],
    window_12h: Dict[str, Any],
    var_trends: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize model-estimated risk signals, trajectory, and data-quality caveats without clinical severity claims."""
    thresh = float(pred_res["threshold"])
    pred_df: pd.DataFrame = pred_res["predictions_df"]
    latest_prob = float(pred_df["PredictedProbability"].iloc[-1])
    max_prob = float(pred_res["max_probability"])

    # Explicit, transparent model-probability band (distinct from validated clinical severity)
    if latest_prob >= thresh:
        model_band = f"Elevated Model Probability (>= {thresh:.2f} classification threshold)"
    elif latest_prob >= 0.30:
        model_band = f"Moderate Model Probability (0.30 to < {thresh:.2f})"
    else:
        model_band = "Lower Model Probability (< 0.30)"

    changing_vars = [
        f"{v} ({t['direction']}: {t['initial']} -> {t['latest']})"
        for v, t in window_12h["trends"].items()
        if t.get("available") and t.get("direction") in ("Increasing", "Decreasing")
    ]

    sparse_labs = [
        f"{v} ({t['missing_pct']:.1f}% missing)"
        for v, t in var_trends.items()
        if v in ("Lactate", "WBC", "Creatinine", "BUN", "Bilirubin_total", "Platelets") and t.get("missing_pct", 100.0) >= 80.0
    ]

    actual_hrs = pred_res.get("actual_sepsis_hours")
    if actual_hrs is not None:
        if actual_hrs > 0 and max_prob < thresh:
            uncertainty_note = (
                f"Potential False-Negative pattern: Actual SepsisLabel=1 occurs for {actual_hrs} hrs, "
                f"yet peak model probability ({max_prob:.4f}) remained below threshold ({thresh:.2f})."
            )
        elif actual_hrs == 0 and max_prob >= thresh:
            uncertainty_note = (
                f"Potential False-Positive pattern: Record has 0 SepsisLabel=1 hours, "
                f"but model probability peaked at {max_prob:.4f} (>= {thresh:.2f})."
            )
        elif actual_hrs > 0 and max_prob >= thresh:
            uncertainty_note = (
                f"Concordant elevated model signal: SepsisLabel=1 occurs for {actual_hrs} hrs "
                f"and peak probability reached {max_prob:.4f} (>= {thresh:.2f})."
            )
        else:
            uncertainty_note = (
                f"Concordant lower model signal: 0 SepsisLabel=1 hours and peak probability {max_prob:.4f} (< {thresh:.2f})."
            )
    else:
        uncertainty_note = "No retrospective SepsisLabel column available."

    return {
        "latest_probability": round(latest_prob, 4),
        "max_probability": round(max_prob, 4),
        "threshold": thresh,
        "model_band": model_band,
        "recent_prob_direction": window_12h["prob_direction"],
        "recent_prob_delta": window_12h["prob_delta"],
        "changing_variable_count": len(changing_vars),
        "changing_variables": changing_vars,
        "data_quality_limitations": (
            f"Sparse laboratory monitoring (>=80% unobserved): {', '.join(sparse_labs)}."
            if sparse_labs
            else "Core laboratory variables were measured more frequently than typical 80% sparsity."
        ),
        "uncertainty_note": uncertainty_note,
        "scope_note": (
            "Model risk bands reflect XGBoost output thresholds on current hourly features, NOT a validated clinical "
            "severity grade (SOFA/qSOFA), and do not forecast exact future deterioration timing."
        ),
    }
