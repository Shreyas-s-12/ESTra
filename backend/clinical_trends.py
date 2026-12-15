"""Clinical variable trend analytics, physiological metadata, and probability curve explanations."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import CLINICAL_COLUMNS, EXISTING_CLINICAL_SUMMARY_CSV, TARGET_COLUMN

PRIORITY_TREND_VARIABLES: List[str] = [
    "HR", "MAP", "SBP", "DBP", "O2Sat", "Temp", "Resp", "Lactate", "WBC", "Creatinine",
]

PHYSIOLOGICAL_SYSTEM_MAP: Dict[str, str] = {
    "HR": "Cardiovascular",
    "MAP": "Cardiovascular",
    "SBP": "Cardiovascular",
    "DBP": "Cardiovascular",
    "Resp": "Respiratory",
    "O2Sat": "Respiratory",
    "EtCO2": "Respiratory",
    "FiO2": "Respiratory",
    "PaCO2": "Respiratory",
    "SaO2": "Respiratory",
    "Temp": "Thermoregulatory / Systemic",
    "Creatinine": "Renal",
    "BUN": "Renal",
    "Potassium": "Renal / Electrolyte",
    "Bilirubin_total": "Hepatic",
    "Bilirubin_direct": "Hepatic",
    "AST": "Hepatic",
    "Alkalinephos": "Hepatic",
    "WBC": "Inflammatory / Immune",
    "Platelets": "Hematologic / Coagulation",
    "Hct": "Hematologic",
    "Hgb": "Hematologic",
    "PTT": "Coagulation",
    "Fibrinogen": "Coagulation",
    "Lactate": "Metabolic / Tissue Perfusion",
    "Glucose": "Metabolic",
    "HCO3": "Metabolic / Acid-Base",
    "BaseExcess": "Metabolic / Acid-Base",
    "pH": "Acid-Base",
    "Calcium": "Electrolyte",
    "Chloride": "Electrolyte",
    "Magnesium": "Electrolyte",
    "Phosphate": "Electrolyte",
    "TroponinI": "Cardiac Marker",
    "Age": "Demographic & ICU Baseline",
    "Gender": "Demographic & ICU Baseline",
    "Unit1": "ICU Context",
    "Unit2": "ICU Context",
    "HospAdmTime": "Pre-ICU Admission Timing",
    "ICULOS": "ICU Time Index",
}

STABILITY_TOLERANCES: Dict[str, float] = {
    "HR": 3.0,
    "MAP": 3.0,
    "SBP": 4.0,
    "DBP": 3.0,
    "O2Sat": 1.0,
    "Temp": 0.25,
    "Resp": 1.5,
    "Lactate": 0.2,
    "WBC": 1.0,
    "Creatinine": 0.15,
}


@lru_cache(maxsize=1)
def get_clinical_metadata_catalog() -> Dict[str, Dict[str, Any]]:
    """Load variable full names, units, categories, and cohort mean/SD from verified summary CSV."""
    catalog: Dict[str, Dict[str, Any]] = {}
    if EXISTING_CLINICAL_SUMMARY_CSV.is_file():
        df = pd.read_csv(EXISTING_CLINICAL_SUMMARY_CSV)
        for row in df.itertuples(index=False):
            var = str(row.variable)
            # Weighted combined mean/SD approximation from non-sepsis & sepsis obs for standardized checks
            n1 = float(getattr(row, "obs_sepsis_n", 0) or 0)
            m1 = float(getattr(row, "obs_sepsis_mean", 0) or 0)
            s1 = float(getattr(row, "obs_sepsis_sd", 1) or 1)
            n0 = float(getattr(row, "obs_non_sepsis_n", 0) or 0)
            m0 = float(getattr(row, "obs_non_sepsis_mean", 0) or 0)
            s0 = float(getattr(row, "obs_non_sepsis_sd", 1) or 1)
            tot = n1 + n0
            comb_mean = ((n1 * m1 + n0 * m0) / tot) if tot > 0 else 0.0
            comb_var = ((max(0.0, n1 - 1) * (s1 ** 2) + max(0.0, n0 - 1) * (s0 ** 2)) / max(1.0, tot - 2)) if tot > 2 else 1.0
            catalog[var] = {
                "variable": var,
                "full_name": str(getattr(row, "full_name", var)),
                "category": str(getattr(row, "category", "Clinical")),
                "unit": str(getattr(row, "unit", "")),
                "system": PHYSIOLOGICAL_SYSTEM_MAP.get(var, str(getattr(row, "category", "Clinical"))),
                "cohort_mean": float(comb_mean),
                "cohort_sd": float(max(1e-6, np.sqrt(comb_var))),
                "rationale": str(getattr(row, "clinical_rationale", "")),
            }

    for var in CLINICAL_COLUMNS:
        if var not in catalog:
            catalog[var] = {
                "variable": var,
                "full_name": var,
                "category": "Clinical",
                "unit": "",
                "system": PHYSIOLOGICAL_SYSTEM_MAP.get(var, "Clinical"),
                "cohort_mean": 0.0,
                "cohort_sd": 1.0,
                "rationale": "",
            }
    return catalog


def describe_feature(feature_name: str) -> Dict[str, str]:
    """Return human-readable name, unit, and system for base features and `_isna` missingness indicators."""
    catalog = get_clinical_metadata_catalog()
    if feature_name.endswith("_isna"):
        base = feature_name[:-5]
        info = catalog.get(base, {"full_name": base, "system": "Clinical"})
        return {
            "full_name": f"Missingness Indicator: {info['full_name']}",
            "unit": "binary (1=unobserved, 0=observed)",
            "system": info.get("system", "Data Availability"),
            "description": f"Indicates whether {info['full_name']} ({base}) was unobserved at that ICU hour.",
        }
    info = catalog.get(feature_name, {"full_name": feature_name, "unit": "", "system": "Clinical", "rationale": ""})
    return {
        "full_name": info["full_name"],
        "unit": info["unit"],
        "system": info["system"],
        "description": f"{info['full_name']} ({info['unit']})" if info["unit"] else info["full_name"],
    }


def _classify_direction(var: str, abs_change: float, std_val: float) -> str:
    tol = STABILITY_TOLERANCES.get(var, max(1e-4, 0.2 * std_val) if std_val > 0 else 1e-4)
    if abs_change > tol:
        return "Increasing"
    if abs_change < -tol:
        return "Decreasing"
    return "Stable"


def compute_variable_trends(
    df_patient: pd.DataFrame,
    variables: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute statistical summaries and trend sentences strictly from available patient measurements."""
    if df_patient.empty:
        return {}

    catalog = get_clinical_metadata_catalog()
    vars_to_check = variables if variables is not None else list(CLINICAL_COLUMNS)
    n_total = len(df_patient)
    hours_col = "Hour" if "Hour" in df_patient.columns else "ICULOS"

    trends: Dict[str, Dict[str, Any]] = {}
    for var in vars_to_check:
        if var not in df_patient.columns:
            continue

        meta = catalog.get(var, {"full_name": var, "unit": "", "system": "Clinical", "rationale": ""})
        sub = df_patient[[hours_col, var]].dropna(subset=[var])
        n_avail = int(len(sub))
        missing_pct = round(100.0 * (n_total - n_avail) / n_total, 2) if n_total else 100.0

        if n_avail == 0:
            trends[var] = {
                "variable": var,
                "full_name": meta["full_name"],
                "unit": meta["unit"],
                "system": meta["system"],
                "available": False,
                "n_available": 0,
                "n_total": n_total,
                "missing_pct": missing_pct,
                "initial": None,
                "initial_hour": None,
                "latest": None,
                "latest_hour": None,
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
                "abs_change": None,
                "pct_change": None,
                "direction": "Unavailable",
                "hours": [],
                "values": [],
                "explanation": f"{meta['full_name']} ({var}) has no recorded measurements in this stay.",
            }
            continue

        hrs = sub[hours_col].to_numpy(dtype=int)
        vals = sub[var].to_numpy(dtype=float)

        init_val = float(vals[0])
        latest_val = float(vals[-1])
        init_hr = int(hrs[0])
        latest_hr = int(hrs[-1])
        min_val = float(np.min(vals))
        max_val = float(np.max(vals))
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=1)) if n_avail > 1 else 0.0
        abs_change = float(latest_val - init_val)
        pct_change = round(100.0 * abs_change / abs(init_val), 2) if abs(init_val) > 1e-6 else None
        direction = "Single Observation" if n_avail == 1 else _classify_direction(var, abs_change, std_val)

        unit_sfx = f" {meta['unit']}" if meta["unit"] and meta["unit"] != "binary" else ""
        if n_avail == 1:
            expl = (
                f"{meta['full_name']} ({var}, {meta['system']}) was recorded once at ICU Hour {init_hr} "
                f"with value {init_val:.2f}{unit_sfx} ({missing_pct:.1f}% missing across {n_total} hours)."
            )
        else:
            verb = {
                "Increasing": "increased",
                "Decreasing": "decreased",
                "Stable": "remained relatively stable",
            }.get(direction, "changed")
            pct_str = f" ({pct_change:+.1f}%)" if pct_change is not None else ""
            expl = (
                f"{meta['full_name']} ({var}, {meta['system']}) {verb} from {init_val:.2f}{unit_sfx} (Hour {init_hr}) "
                f"to {latest_val:.2f}{unit_sfx} (Hour {latest_hr}), change {abs_change:+.2f}{unit_sfx}{pct_str} "
                f"[min {min_val:.2f}, max {max_val:.2f}, mean {mean_val:.2f} ± {std_val:.2f}]."
            )

        trends[var] = {
            "variable": var,
            "full_name": meta["full_name"],
            "unit": meta["unit"],
            "system": meta["system"],
            "available": True,
            "n_available": n_avail,
            "n_total": n_total,
            "missing_pct": missing_pct,
            "initial": round(init_val, 3),
            "initial_hour": init_hr,
            "latest": round(latest_val, 3),
            "latest_hour": latest_hr,
            "min": round(min_val, 3),
            "max": round(max_val, 3),
            "mean": round(mean_val, 3),
            "std": round(std_val, 3),
            "abs_change": round(abs_change, 3),
            "pct_change": pct_change,
            "direction": direction,
            "hours": hrs.tolist(),
            "values": vals.tolist(),
            "explanation": expl,
        }
    return trends


def explain_probability_curve(pred_res: Dict[str, Any]) -> Dict[str, Any]:
    """Build exact quantitative breakdown and narrative explanation for a patient's hourly probability curve."""
    pred_df: pd.DataFrame = pred_res["predictions_df"]
    thresh = float(pred_res["threshold"])
    hours = pred_df["Hour"].to_numpy(dtype=int)
    probs = pred_df["PredictedProbability"].to_numpy(dtype=float)
    preds = pred_df["PredictedClass"].to_numpy(dtype=int)

    n_obs = len(pred_df)
    first_hr = int(hours[0])
    last_hr = int(hours[-1])
    init_p = float(probs[0])
    latest_p = float(probs[-1])
    delta_p = latest_p - init_p

    max_idx = int(np.argmax(probs))
    min_idx = int(np.argmin(probs))
    max_p, max_hr = float(probs[max_idx]), int(hours[max_idx])
    min_p, min_hr = float(probs[min_idx]), int(hours[min_idx])
    mean_p = float(np.mean(probs))

    cross_indices = np.where(probs >= thresh)[0]
    first_cross_hr = int(hours[cross_indices[0]]) if len(cross_indices) > 0 else None

    if len(probs) > 1:
        diffs = np.diff(probs)
        inc_i = int(np.argmax(diffs))
        dec_i = int(np.argmin(diffs))
        max_inc_hr = int(hours[inc_i + 1])
        max_inc_delta = float(diffs[inc_i])
        max_dec_hr = int(hours[dec_i + 1])
        max_dec_delta = float(diffs[dec_i])
    else:
        max_inc_hr, max_inc_delta = last_hr, 0.0
        max_dec_hr, max_dec_delta = last_hr, 0.0

    # Actual retrospective label breakdown
    has_actual = "ActualSepsisLabel" in pred_df.columns
    if has_actual:
        y_act = pred_df["ActualSepsisLabel"].to_numpy(dtype=int)
        pos_mask = y_act == 1
        pos_hrs = int(pos_mask.sum())
        neg_hrs = int((~pos_mask).sum())
        first_sep_hr = int(hours[np.where(pos_mask)[0][0]]) if pos_hrs > 0 else None
        is_sepsis = pos_hrs > 0
        tp_hrs = int(((preds == 1) & pos_mask).sum())
        fn_hrs = int(((preds == 0) & pos_mask).sum())
        fp_hrs = int(((preds == 1) & (~pos_mask)).sum())
        tn_hrs = int(((preds == 0) & (~pos_mask)).sum())
    else:
        pos_hrs = neg_hrs = 0
        first_sep_hr = None
        is_sepsis = False
        tp_hrs = fn_hrs = fp_hrs = tn_hrs = 0

    if delta_p > 0.05:
        trend_dir = "Increasing"
    elif delta_p < -0.05:
        trend_dir = "Decreasing"
    else:
        trend_dir = "Relatively Stable"

    pid = pred_res["patient_id"]
    ds = pred_res["dataset"]
    parts = [
        f"Patient {pid} ({ds}) was analysed across {n_obs} hourly ICU observations (Hour {first_hr} to Hour {last_hr}).",
        f"Model-estimated probability {trend_dir.lower()} overall from {init_p:.4f} (Hour {first_hr}) to {latest_p:.4f} (Hour {last_hr}), "
        f"peaking at {max_p:.4f} (Hour {max_hr}) with minimum {min_p:.4f} (Hour {min_hr}) and stay mean {mean_p:.4f}.",
    ]
    if first_cross_hr is not None:
        parts.append(
            f"The predicted probability first crossed the configured threshold ({thresh:.2f}) at ICU Hour {first_cross_hr} "
            f"({int(len(cross_indices))} predicted-positive hours, {n_obs - int(len(cross_indices))} predicted-negative hours)."
        )
    else:
        parts.append(
            f"The predicted probability never crossed the configured threshold ({thresh:.2f}) across all {n_obs} hours "
            f"(0 predicted-positive hours)."
        )

    if len(probs) > 1:
        parts.append(
            f"Largest hour-to-hour increase occurred at Hour {max_inc_hr} ({max_inc_delta:+.4f}); "
            f"largest decrease occurred at Hour {max_dec_hr} ({max_dec_delta:+.4f})."
        )

    if has_actual:
        if is_sepsis:
            parts.append(
                f"Retrospective ground truth: Actual SepsisLabel became positive (1) at ICU Hour {first_sep_hr} "
                f"({pos_hrs} positive-label hours, {neg_hrs} negative-label hours). "
                f"Alignment at threshold {thresh:.2f}: TP={tp_hrs} hrs, FN={fn_hrs} hrs, FP={fp_hrs} hrs, TN={tn_hrs} hrs."
            )
            if first_cross_hr is not None and first_sep_hr is not None:
                lead = first_sep_hr - first_cross_hr
                if lead > 0:
                    parts.append(f"Retrospectively, the first threshold crossing preceded the first SepsisLabel=1 hour by {lead} hours.")
                elif lead < 0:
                    parts.append(f"Retrospectively, the first threshold crossing occurred {-lead} hours after the first SepsisLabel=1 hour.")
                else:
                    parts.append("Retrospectively, the first threshold crossing coincided with the first SepsisLabel=1 hour.")
        else:
            parts.append(
                f"Retrospective ground truth: Non-Sepsis record (0 positive-label hours across {neg_hrs} observations). "
                f"Threshold {thresh:.2f} alignment: TN={tn_hrs} hrs, FP={fp_hrs} hrs."
            )

    legend_guide = (
        "Chart Guide: X-axis = ICU Hour (stay timeline) | Y-axis = XGBoost Predicted Probability [0, 1] | "
        "Blue curve = hourly predicted probability | Orange dashed line = classification threshold | "
        "Orange markers = predicted-positive hours (>= threshold) | Blue markers = predicted-negative hours (< threshold) | "
        "Shaded red band = retrospective Actual SepsisLabel=1 hours (reference ground truth only)."
    )

    return {
        "patient_id": pid,
        "dataset": ds,
        "total_observations": n_obs,
        "first_hour": first_hr,
        "last_hour": last_hr,
        "initial_probability": round(init_p, 4),
        "latest_probability": round(latest_p, 4),
        "probability_delta": round(delta_p, 4),
        "trend_direction": trend_dir,
        "max_probability": round(max_p, 4),
        "max_probability_hour": max_hr,
        "min_probability": round(min_p, 4),
        "min_probability_hour": min_hr,
        "mean_probability": round(mean_p, 4),
        "threshold": thresh,
        "first_threshold_crossing": first_cross_hr,
        "predicted_positive_hours": int((preds == 1).sum()),
        "predicted_negative_hours": int((preds == 0).sum()),
        "is_sepsis_patient": is_sepsis,
        "pos_label_hours": pos_hrs,
        "neg_label_hours": neg_hrs,
        "first_sepsis_hour": first_sep_hr,
        "max_increase_hour": max_inc_hr,
        "max_increase_delta": round(max_inc_delta, 4),
        "max_decrease_hour": max_dec_hr,
        "max_decrease_delta": round(max_dec_delta, 4),
        "alignment": {"tp": tp_hrs, "fn": fn_hrs, "fp": fp_hrs, "tn": tn_hrs},
        "narrative": " ".join(parts),
        "legend_guide": legend_guide,
    }
