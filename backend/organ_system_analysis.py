"""Research-oriented physiological organ-system signal grouping grounded in observed ESTra measurements."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.clinical_trends import compute_variable_trends, get_clinical_metadata_catalog

ORGAN_SYSTEM_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "Cardiovascular": {
        "variables": ["HR", "MAP", "SBP", "DBP"],
        "note": "Tracks heart rate and arterial blood pressure signals; excludes vasopressor dose (not in dataset).",
    },
    "Respiratory": {
        "variables": ["Resp", "O2Sat", "FiO2", "PaCO2", "SaO2"],
        "note": "Tracks respiratory rate and oxygenation indices.",
    },
    "Renal": {
        "variables": ["Creatinine", "BUN"],
        "note": "Tracks renal lab markers Creatinine and BUN; hourly urine output is not available in PhysioNet 2019.",
    },
    "Hepatic": {
        "variables": ["Bilirubin_total", "Bilirubin_direct", "AST", "Alkalinephos"],
        "note": "Tracks hepatic bilirubin and liver enzymes when measured in ICU labs.",
    },
    "Inflammatory / Immune": {
        "variables": ["WBC", "Temp"],
        "note": "Tracks white blood cell count and body temperature systemic response signals.",
    },
    "Metabolic / Tissue Perfusion": {
        "variables": ["Lactate", "HCO3", "pH", "BaseExcess", "Glucose"],
        "note": "Tracks tissue perfusion and acid-base metabolic markers.",
    },
}


def analyze_organ_systems(
    pred_res: Dict[str, Any],
    patient_shap: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summarize observed physiological system measurements, changes, and SHAP signals (not organ failure)."""
    df_patient: pd.DataFrame = pred_res["patient_df"]
    catalog = get_clinical_metadata_catalog()
    trends = compute_variable_trends(df_patient)

    shap_lookup: Dict[str, Dict[str, Any]] = {}
    if patient_shap is not None and not patient_shap["ranking_df"].empty:
        for row in patient_shap["ranking_df"].itertuples(index=False):
            shap_lookup[str(row.feature)] = {
                "mean_abs_shap": float(row.mean_abs_shap),
                "mean_signed_shap": float(row.mean_signed_shap),
            }

    systems_out: Dict[str, Dict[str, Any]] = {}
    strongest_sys = None
    strongest_score = -1.0

    for sys_name, spec in ORGAN_SYSTEM_DEFINITIONS.items():
        var_list = [v for v in spec["variables"] if v in df_patient.columns]
        avail_details: List[str] = []
        changes_details: List[str] = []
        avail_count = 0
        z_deviations: List[float] = []
        sys_shap_abs = 0.0
        sys_shap_signed = 0.0
        var_rows: List[Dict[str, Any]] = []

        for v in var_list:
            t = trends.get(v)
            s_base = shap_lookup.get(v, {"mean_abs_shap": 0.0, "mean_signed_shap": 0.0})
            s_isna = shap_lookup.get(f"{v}_isna", {"mean_abs_shap": 0.0, "mean_signed_shap": 0.0})
            v_shap = s_base["mean_abs_shap"]
            sys_shap_abs += v_shap + s_isna["mean_abs_shap"]
            sys_shap_signed += s_base["mean_signed_shap"] + s_isna["mean_signed_shap"]

            if t and t["available"]:
                avail_count += 1
                avail_details.append(f"{v}={t['latest']} (mean {t['mean']}, n={t['n_available']})")
                if t["n_available"] > 1 and t["abs_change"] is not None:
                    changes_details.append(f"{v}: {t['initial']}->{t['latest']} ({t['direction']})")
                cat_info = catalog.get(v, {"cohort_mean": 0.0, "cohort_sd": 1.0})
                sd = max(1e-6, float(cat_info["cohort_sd"]))
                # Peak standardized deviation from overall cohort mean as descriptive signal intensity
                dev_hi = abs(float(t["max"]) - float(cat_info["cohort_mean"])) / sd
                dev_lo = abs(float(t["min"]) - float(cat_info["cohort_mean"])) / sd
                z_deviations.append(max(dev_hi, dev_lo))
                var_rows.append(
                    {
                        "System": sys_name,
                        "Variable": v,
                        "Measured": f"{t['n_available']}/{t['n_total']}",
                        "Initial": t["initial"],
                        "Latest": t["latest"],
                        "Min–Max": f"{t['min']}–{t['max']}",
                        "Direction": t["direction"],
                        "Mean |SHAP| (value)": round(v_shap, 4),
                    }
                )
            else:
                var_rows.append(
                    {
                        "System": sys_name,
                        "Variable": v,
                        "Measured": f"0/{len(df_patient)}",
                        "Initial": "Not Measured",
                        "Latest": "Not Measured",
                        "Min–Max": "--",
                        "Direction": "Unavailable",
                        "Mean |SHAP| (value)": round(v_shap, 4),
                    }
                )

        if avail_count == 0:
            status_txt = "Insufficient clinical measurements to assess this physiological system."
            signal_score = 0.0
        else:
            max_z = float(np.max(z_deviations)) if z_deviations else 0.0
            mean_z = float(np.mean(z_deviations)) if z_deviations else 0.0
            signal_score = round(0.6 * max_z + 0.4 * mean_z, 3)
            if max_z >= 2.0:
                status_txt = f"Notable deviation observed vs cohort baseline (peak |z|={max_z:.2f})."
            elif max_z >= 1.0:
                status_txt = f"Moderate measurement variation observed (peak |z|={max_z:.2f})."
            else:
                status_txt = f"Measurements remained close to cohort mean (peak |z|={max_z:.2f})."

            if signal_score > strongest_score:
                strongest_score = signal_score
                strongest_sys = sys_name

        systems_out[sys_name] = {
            "system": sys_name,
            "available_variables": avail_count,
            "total_variables": len(var_list),
            "sufficient_data": avail_count > 0,
            "status_summary": status_txt,
            "measurements_summary": "; ".join(avail_details) if avail_details else "No observed measurements.",
            "changes_summary": "; ".join(changes_details) if changes_details else "No multi-point trend.",
            "signal_intensity_z": signal_score,
            "system_shap_abs": round(sys_shap_abs, 4),
            "system_shap_signed": round(sys_shap_signed, 4),
            "var_rows": var_rows,
            "limitation_note": spec["note"],
        }

    if strongest_sys is None:
        strongest_msg = "Insufficient clinical measurements across physiological systems to identify a dominant abnormality signal."
    else:
        st_d = systems_out[strongest_sys]
        strongest_msg = (
            f"{strongest_sys} exhibits the strongest observed measurement deviation signal in this patient's "
            f"available data (cohort |z| index={st_d['signal_intensity_z']:.2f}; {st_d['changes_summary'] or st_d['measurements_summary']}). "
            "Research summary only — does not diagnose organ failure or establish SOFA/qSOFA scoring."
        )

    return {
        "patient_id": pred_res["patient_id"],
        "systems": systems_out,
        "strongest_signal_system": strongest_sys,
        "strongest_signal_summary": strongest_msg,
    }
