"""Automatic data-grounded clinical summary generator (Sections A through M)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from backend.clinical_trends import explain_probability_curve
from backend.organ_system_analysis import analyze_organ_systems
from backend.time_window_analysis import analyze_12hour_window, analyze_deterioration_and_risk
from config import RESEARCH_DISCLAIMER


def generate_clinical_summary(
    pred_res: Dict[str, Any],
    var_trends: Dict[str, Any],
    curve_info: Optional[Dict[str, Any]] = None,
    window_12h: Optional[Dict[str, Any]] = None,
    patient_shap: Optional[Dict[str, Any]] = None,
    population_shap: Optional[Dict[str, Any]] = None,
    organ_summary: Optional[Dict[str, Any]] = None,
    comparison: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate structured A–M narrative grounded strictly in calculated ESTra values."""
    if curve_info is None:
        curve_info = explain_probability_curve(pred_res)
    if window_12h is None:
        window_12h = analyze_12hour_window(pred_res, "last_12")
    if organ_summary is None:
        organ_summary = analyze_organ_systems(pred_res, patient_shap)
    risk_summary = analyze_deterioration_and_risk(pred_res, window_12h, var_trends)

    pid = pred_res["patient_id"]
    ds = pred_res["dataset"]
    n_obs = curve_info["total_observations"]

    # Vital change summary lines
    vital_clauses: List[str] = []
    for v in ("HR", "MAP", "SBP", "O2Sat", "Temp", "Resp", "Lactate", "WBC", "Creatinine"):
        t = var_trends.get(v)
        if t and t["available"]:
            if t["n_available"] > 1:
                vital_clauses.append(f"{v} changed from {t['initial']} to {t['latest']} {t['unit']} ({t['direction']})")
            else:
                vital_clauses.append(f"{v} measured once at {t['initial']} {t['unit']}")
        elif t:
            vital_clauses.append(f"{v}: unobserved")

    # Top 10 patient & population SHAP features
    if patient_shap is not None and not patient_shap["ranking_df"].empty:
        top_p_rows = patient_shap["ranking_df"].head(10)
        top_p_txt = "; ".join(
            f"#{r.rank} {r.feature} (|SHAP|={r.mean_abs_shap:.4f}, {r.direction}, hr_val={r.patient_value_at_hour})"
            for r in top_p_rows.itertuples(index=False)
        )
    else:
        top_p_txt = "Patient SHAP ranking not yet computed."

    if population_shap is not None and not population_shap["ranking_df"].empty:
        top_pop_txt = ", ".join(
            f"{r.feature} ({r.mean_abs_shap:.4f})"
            for r in population_shap["ranking_df"].head(10).itertuples(index=False)
        )
    else:
        top_pop_txt = "Population SHAP ranking available on Explainability tab."

    sys_lines = [
        f"• {name}: {s['status_summary']} [Obs: {s['measurements_summary']} | Changes: {s['changes_summary']}]"
        for name, s in organ_summary["systems"].items()
    ]

    if comparison is not None:
        p2_res = comparison["patient2"]["pred"]
        comp_txt = (
            f"Compared against Patient {p2_res['patient_id']} ({p2_res['dataset']}, "
            f"{len(p2_res['patient_df'])} hrs, {comparison['cohort_mode']}). "
            + " ".join(comparison["findings"][:4])
        )
        sim_txt = (
            "Most similar clinical variables: "
            + (", ".join(comparison["most_similar_variables"]) or "Insufficient common variables")
            + f". Risk trajectory MAPD={comparison['risk_trajectory_similarity']['mapd']}."
        )
        diff_txt = (
            "Most different clinical variables: "
            + (", ".join(comparison["most_different_variables"]) or "Insufficient common variables")
            + "."
        )
    else:
        comp_txt = "No second patient selected for side-by-side comparison. Use the Patient Comparison tab to pair another patient."
        sim_txt = "N/A (single-patient analysis mode)."
        diff_txt = "N/A (single-patient analysis mode)."

    sections: List[tuple[str, str]] = [
        ("A. PATIENT OVERVIEW", f"Patient {pid} has {n_obs} hourly ICU observations in {ds} (Hours {curve_info['first_hour']} to {curve_info['last_hour']})."),
        (
            "B. ACTUAL SEPSISLABEL STATUS",
            (
                f"Retrospective SepsisLabel is Positive ({curve_info['pos_label_hours']} positive hours starting at Hour {curve_info['first_sepsis_hour']}, "
                f"{curve_info['neg_label_hours']} negative hours)."
                if curve_info["is_sepsis_patient"]
                else f"Retrospective SepsisLabel is Non-Sepsis (0 positive hours across all {n_obs} observations)."
            ),
        ),
        (
            "C. PREDICTED SEPSIS PROBABILITY",
            f"Current/latest model-estimated probability is {curve_info['latest_probability']:.4f} ({risk_summary['model_band']}); "
            f"stay peak is {curve_info['max_probability']:.4f} (Hour {curve_info['max_probability_hour']}) and stay mean is {curve_info['mean_probability']:.4f}.",
        ),
        ("D. HOURLY PROBABILITY TREND", curve_info["narrative"]),
        ("E. MAJOR VITAL-SIGN & LAB CHANGES", "; ".join(vital_clauses) + "."),
        (
            "F. TOP 10 INFLUENTIAL VARIABLES (SHAP FEATURE CONTRIBUTION)",
            f"Individual Patient Top 10 (evaluated around Hour {patient_shap['selected_hour'] if patient_shap else curve_info['max_probability_hour']}): {top_p_txt}\n"
            f"Population Top 10 Reference: {top_pop_txt}\nNote: Feature contributions reflect model attribution, not clinical causation.",
        ),
        (
            "G. PHYSIOLOGICAL SYSTEM SIGNALS (RESEARCH SUMMARY)",
            organ_summary["strongest_signal_summary"] + "\n" + "\n".join(sys_lines),
        ),
        ("H. TWELVE-HOUR HISTORICAL ANALYSIS", window_12h["narrative"]),
        ("I. COMPARISON WITH SECOND PATIENT", comp_txt),
        ("J. IMPORTANT SIMILARITIES", sim_txt),
        ("K. IMPORTANT DIFFERENCES", diff_txt),
        ("L. POSSIBLE MODEL ERRORS & UNCERTAINTY", f"{risk_summary['uncertainty_note']} {risk_summary['data_quality_limitations']} {risk_summary['scope_note']}"),
        (
            "M. FINAL RESEARCH-ORIENTED INTERPRETATION",
            f"In summary, Patient {pid} ({ds}) shows {curve_info['trend_direction'].lower()} hourly model-estimated risk "
            f"(latest {curve_info['latest_probability']:.4f}, peak {curve_info['max_probability']:.4f}, threshold {curve_info['threshold']:.2f}). "
            f"{organ_summary['strongest_signal_summary']} {RESEARCH_DISCLAIMER}",
        ),
    ]

    formatted_text = "\n\n".join(f"{title}\n{body}" for title, body in sections)
    return {
        "patient_id": pid,
        "dataset": ds,
        "sections": sections,
        "text": formatted_text,
        "risk_summary": risk_summary,
    }
