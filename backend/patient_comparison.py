"""Two-patient comparison, aligned similarity metrics, and clinical trajectory contrast engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.clinical_trends import (
    PRIORITY_TREND_VARIABLES,
    compute_variable_trends,
    explain_probability_curve,
    get_clinical_metadata_catalog,
)
from backend.explainability import compute_patient_shap
from backend.organ_system_analysis import analyze_organ_systems
from backend.prediction import predict_for_patient
from backend.time_window_analysis import analyze_12hour_window

COMPARISON_CORE_VARIABLES: List[str] = [
    "HR", "MAP", "SBP", "DBP", "O2Sat", "Resp", "Temp", "Lactate", "WBC", "Creatinine", "BUN", "Platelets", "Glucose",
]


def _var_stat(df: pd.DataFrame, var: str, fn: str) -> str:
    if var not in df.columns:
        return "Not in schema"
    s = df[var].dropna()
    if s.empty:
        return "Not Measured"
    val = {
        "max": float(s.max()),
        "min": float(s.min()),
        "mean": float(s.mean()),
    }[fn]
    return f"{val:.2f}"


def _build_aligned_series(
    res1: Dict[str, Any],
    res2: Dict[str, Any],
) -> Dict[str, Any]:
    """Align Patient 1 and Patient 2 along comparable time index (first SepsisLabel=1 or ICU start)."""
    df1 = res1["patient_df"].merge(
        res1["predictions_df"][["Hour", "PredictedProbability", "PredictedClass"]], on="Hour", how="left"
    )
    df2 = res2["patient_df"].merge(
        res2["predictions_df"][["Hour", "PredictedProbability", "PredictedClass"]], on="Hour", how="left"
    )

    h1_sep = res1.get("actual_sepsis_hours") or 0
    h2_sep = res2.get("actual_sepsis_hours") or 0

    if h1_sep > 0 and h2_sep > 0:
        first1 = int(res1["predictions_df"].loc[res1["predictions_df"]["ActualSepsisLabel"] == 1, "Hour"].iloc[0])
        first2 = int(res2["predictions_df"].loc[res2["predictions_df"]["ActualSepsisLabel"] == 1, "Hour"].iloc[0])
        df1 = df1.assign(AlignedHour=df1["Hour"] - first1)
        df2 = df2.assign(AlignedHour=df2["Hour"] - first2)
        common = sorted(set(df1["AlignedHour"]).intersection(set(df2["AlignedHour"])))
        if len(common) >= 4:
            return {
                "method": "Relative to First SepsisLabel=1 Observation (Hour - FirstSepsisHour)",
                "x_label": "Hours Relative to First SepsisLabel=1 (0 = Onset Label)",
                "common_hours": common,
                "df1_aligned": df1[df1["AlignedHour"].isin(common)].sort_values("AlignedHour").reset_index(drop=True),
                "df2_aligned": df2[df2["AlignedHour"].isin(common)].sort_values("AlignedHour").reset_index(drop=True),
            }

    df1 = df1.assign(AlignedHour=df1["Hour"])
    df2 = df2.assign(AlignedHour=df2["Hour"])
    common = sorted(set(df1["AlignedHour"]).intersection(set(df2["AlignedHour"])))
    return {
        "method": "ICU Observation Start (Aligned Hour 1..N across common stay length)",
        "x_label": "Common ICU Hours From Admission Start",
        "common_hours": common,
        "df1_aligned": df1[df1["AlignedHour"].isin(common)].sort_values("AlignedHour").reset_index(drop=True),
        "df2_aligned": df2[df2["AlignedHour"].isin(common)].sort_values("AlignedHour").reset_index(drop=True),
    }


def compare_patients(
    dataset1: str,
    patient_id1: str,
    dataset2: str,
    patient_id2: str,
    threshold: float = 0.50,
    compute_shap: bool = True,
) -> Dict[str, Any]:
    """Run full verified predictions, aligned similarity metrics, organ signals, and comparative insights."""
    res1 = predict_for_patient(dataset1, patient_id1, threshold=threshold, save_csv=False)
    res2 = predict_for_patient(dataset2, patient_id2, threshold=threshold, save_csv=False)

    curve1 = explain_probability_curve(res1)
    curve2 = explain_probability_curve(res2)
    trends1 = compute_variable_trends(res1["patient_df"], PRIORITY_TREND_VARIABLES)
    trends2 = compute_variable_trends(res2["patient_df"], PRIORITY_TREND_VARIABLES)
    win1 = analyze_12hour_window(res1, "last_12")
    win2 = analyze_12hour_window(res2, "last_12")

    shap1 = compute_patient_shap(res1) if compute_shap else None
    shap2 = compute_patient_shap(res2) if compute_shap else None
    org1 = analyze_organ_systems(res1, shap1)
    org2 = analyze_organ_systems(res2, shap2)

    df1, df2 = res1["patient_df"], res2["patient_df"]
    p1_sep_hrs = int(res1.get("actual_sepsis_hours") or 0)
    p2_sep_hrs = int(res2.get("actual_sepsis_hours") or 0)
    p1_is_sep = p1_sep_hrs > 0
    p2_is_sep = p2_sep_hrs > 0

    def _sepsis_desc(res: Dict[str, Any], is_sep: bool, sep_hrs: int) -> str:
        n_tot = len(res["patient_df"])
        if is_sep and sep_hrs < n_tot:
            return f"Sepsis-Positive (Mixed: {sep_hrs} pos / {n_tot - sep_hrs} neg hrs)"
        if is_sep:
            return f"Sepsis-Positive ({sep_hrs}/{n_tot} hrs)"
        return f"Non-Sepsis (0 pos / {n_tot} neg hrs)"

    # Section 4A: Side-by-side overview table
    overview_rows = [
        {"Parameter": "Patient ID", "Patient 1": res1["patient_id"], "Patient 2": res2["patient_id"]},
        {"Parameter": "Dataset", "Patient 1": res1["dataset"], "Patient 2": res2["dataset"]},
        {"Parameter": "Observations", "Patient 1": len(df1), "Patient 2": len(df2)},
        {"Parameter": "Sepsis Status (Actual Labels)", "Patient 1": _sepsis_desc(res1, p1_is_sep, p1_sep_hrs), "Patient 2": _sepsis_desc(res2, p2_is_sep, p2_sep_hrs)},
        {"Parameter": "Maximum Probability", "Patient 1": f"{curve1['max_probability']:.4f} (Hr {curve1['max_probability_hour']})", "Patient 2": f"{curve2['max_probability']:.4f} (Hr {curve2['max_probability_hour']})"},
        {"Parameter": "Mean Probability", "Patient 1": f"{curve1['mean_probability']:.4f}", "Patient 2": f"{curve2['mean_probability']:.4f}"},
        {"Parameter": "Latest Probability", "Patient 1": f"{curve1['latest_probability']:.4f}", "Patient 2": f"{curve2['latest_probability']:.4f}"},
        {"Parameter": "Maximum HR", "Patient 1": _var_stat(df1, "HR", "max"), "Patient 2": _var_stat(df2, "HR", "max")},
        {"Parameter": "Mean HR", "Patient 1": _var_stat(df1, "HR", "mean"), "Patient 2": _var_stat(df2, "HR", "mean")},
        {"Parameter": "Minimum MAP", "Patient 1": _var_stat(df1, "MAP", "min"), "Patient 2": _var_stat(df2, "MAP", "min")},
        {"Parameter": "Mean MAP", "Patient 1": _var_stat(df1, "MAP", "mean"), "Patient 2": _var_stat(df2, "MAP", "mean")},
        {"Parameter": "Maximum Lactate", "Patient 1": _var_stat(df1, "Lactate", "max"), "Patient 2": _var_stat(df2, "Lactate", "max")},
        {"Parameter": "Minimum O2Sat", "Patient 1": _var_stat(df1, "O2Sat", "min"), "Patient 2": _var_stat(df2, "O2Sat", "min")},
    ]
    overview_df = pd.DataFrame(overview_rows)

    # Section 4B: Aligned similarity & physiological comparison
    aligned = _build_aligned_series(res1, res2)
    a1, a2 = aligned["df1_aligned"], aligned["df2_aligned"]
    w_len = len(aligned["common_hours"])
    catalog = get_clinical_metadata_catalog()

    p_vec1 = a1["PredictedProbability"].to_numpy(dtype=float)
    p_vec2 = a2["PredictedProbability"].to_numpy(dtype=float)
    if w_len >= 2 and np.std(p_vec1) > 1e-9 and np.std(p_vec2) > 1e-9:
        risk_corr = float(np.corrcoef(p_vec1, p_vec2)[0, 1])
    else:
        risk_corr = float("nan")
    risk_mapd = float(np.mean(np.abs(p_vec1 - p_vec2))) if w_len > 0 else float("nan")
    denom = float(np.linalg.norm(p_vec1) * np.linalg.norm(p_vec2))
    risk_cosine = float(np.dot(p_vec1, p_vec2) / denom) if denom > 1e-9 else float("nan")

    var_sim_rows: List[Dict[str, Any]] = []
    for var in COMPARISON_CORE_VARIABLES:
        if var not in a1.columns or var not in a2.columns:
            continue
        s1_full = df1[var].dropna()
        s2_full = df2[var].dropna()
        if s1_full.empty or s2_full.empty:
            continue

        cat = catalog.get(var, {"full_name": var, "unit": "", "cohort_mean": 0.0, "cohort_sd": 1.0})
        sd = max(1e-6, float(cat["cohort_sd"]))
        m1, m2 = float(s1_full.mean()), float(s2_full.mean())
        z_level_diff = abs(m1 - m2) / sd

        pair_mask = a1[var].notna() & a2[var].notna()
        n_paired = int(pair_mask.sum())
        if n_paired >= 3:
            v1 = a1.loc[pair_mask, var].to_numpy(dtype=float)
            v2 = a2.loc[pair_mask, var].to_numpy(dtype=float)
            trend_r = float(np.corrcoef(v1, v2)[0, 1]) if (np.std(v1) > 1e-9 and np.std(v2) > 1e-9) else float("nan")
            aligned_mae_z = float(np.mean(np.abs((v1 - v2) / sd)))
        else:
            trend_r = float("nan")
            aligned_mae_z = z_level_diff

        var_sim_rows.append(
            {
                "Variable": var,
                "Full Name": cat["full_name"],
                "P1 Mean (n)": f"{m1:.2f} (n={len(s1_full)})",
                "P2 Mean (n)": f"{m2:.2f} (n={len(s2_full)})",
                "Mean Diff (P1 - P2)": round(m1 - m2, 3),
                "Std Level Diff (|Δz|)": round(z_level_diff, 3),
                "Aligned Trend r": round(trend_r, 3) if not np.isnan(trend_r) else None,
                "Paired Aligned Hrs": n_paired,
                "Aligned |Δz|": round(aligned_mae_z, 3),
            }
        )

    sim_df = pd.DataFrame(var_sim_rows)
    most_similar: List[str] = []
    most_different: List[str] = []
    if not sim_df.empty:
        sorted_sim = sim_df.sort_values("Std Level Diff (|Δz|)", ascending=True)
        most_similar = [
            f"{r['Variable']} (|Δz|={r['Std Level Diff (|Δz|)']:.2f}, P1={r['P1 Mean (n)']}, P2={r['P2 Mean (n)']})"
            for _, r in sorted_sim.head(3).iterrows()
        ]
        sorted_diff = sim_df.sort_values("Std Level Diff (|Δz|)", ascending=False)
        most_different = [
            f"{r['Variable']} (|Δz|={r['Std Level Diff (|Δz|)']:.2f}, Δ={r['Mean Diff (P1 - P2)']:+.2f})"
            for _, r in sorted_diff.head(3).iterrows()
        ]

    # Section 4C, 4D, 4E: Specific quantitative explanations
    findings: List[str] = []
    findings.append(
        f"Timeline Alignment Method: {aligned['method']} over {w_len} overlapping hours."
    )
    findings.append(
        f"Probability Trajectory Similarity (Aligned): Mean Absolute Probability Difference = "
        f"{risk_mapd:.4f}, Cosine Similarity = {risk_cosine:.3f}, "
        f"Pearson Trend Correlation = {f'{risk_corr:.3f}' if not np.isnan(risk_corr) else 'Insufficient variance/overlap'}."
    )

    if (p1_is_sep and p1_sep_hrs < len(df1)) or (p2_is_sep and p2_sep_hrs < len(df2)):
        findings.append(
            "Mixed Labels Detected: PhysioNet early-warning records transition from SepsisLabel=0 pre-onset hours "
            "to SepsisLabel=1 hours later in the ICU stay; both phases are retained without imputation."
        )

    # HR & Vital Change comparisons
    hr1, hr2 = trends1.get("HR"), trends2.get("HR")
    if hr1 and hr2 and hr1["available"] and hr2["available"]:
        c1 = hr1["abs_change"] or 0.0
        c2 = hr2["abs_change"] or 0.0
        if abs(c1) > abs(c2) + 3.0:
            findings.append(
                f"Heart Rate Trajectory: {res1['patient_id']} exhibited a larger HR change ({c1:+.1f} bpm, {hr1['initial']}->{hr1['latest']}) "
                f"compared with {res2['patient_id']} ({c2:+.1f} bpm, {hr2['initial']}->{hr2['latest']})."
            )
        elif abs(c2) > abs(c1) + 3.0:
            findings.append(
                f"Heart Rate Trajectory: {res2['patient_id']} exhibited a larger HR change ({c2:+.1f} bpm, {hr2['initial']}->{hr2['latest']}) "
                f"compared with {res1['patient_id']} ({c1:+.1f} bpm, {hr1['initial']}->{hr1['latest']})."
            )
        else:
            findings.append(
                f"Heart Rate Trajectory: Similar net HR shift ({res1['patient_id']} {c1:+.1f} bpm vs {res2['patient_id']} {c2:+.1f} bpm)."
            )

    if p1_is_sep and p2_is_sep:
        cohort_mode = "Two Sepsis-Positive Patients"
        higher_prob_pid = res1["patient_id"] if curve1["max_probability"] >= curve2["max_probability"] else res2["patient_id"]
        findings.append(
            f"Two-Sepsis Model Probability Comparison: {higher_prob_pid} reached a higher peak predicted probability "
            f"({res1['patient_id']} max={curve1['max_probability']:.4f}/mean={curve1['mean_probability']:.4f} vs "
            f"{res2['patient_id']} max={curve2['max_probability']:.4f}/mean={curve2['mean_probability']:.4f}). "
            "Note: Higher XGBoost probability does not establish greater clinical severity on its own."
        )
        map1, map2 = trends1.get("MAP"), trends2.get("MAP")
        if map1 and map2 and map1["available"] and map2["available"]:
            lower_map_pid = res1["patient_id"] if map1["min"] <= map2["min"] else res2["patient_id"]
            findings.append(
                f"MAP Comparison: {lower_map_pid} recorded lower minimum MAP ({res1['patient_id']} min={map1['min']} vs {res2['patient_id']} min={map2['min']} mm Hg)."
            )
        o1, o2 = trends1.get("O2Sat"), trends2.get("O2Sat")
        if o1 and o2 and o1["available"] and o2["available"]:
            lower_o2_pid = res1["patient_id"] if o1["min"] <= o2["min"] else res2["patient_id"]
            findings.append(
                f"Oxygenation (O2Sat): {lower_o2_pid} recorded lower minimum O2Sat ({res1['patient_id']} min={o1['min']}% vs {res2['patient_id']} min={o2['min']}%)."
            )
        lac1, lac2 = trends1.get("Lactate"), trends2.get("Lactate")
        if lac1 and lac2 and lac1["available"] and lac2["available"]:
            hi_lac = res1["patient_id"] if lac1["max"] >= lac2["max"] else res2["patient_id"]
            findings.append(
                f"Lactate Comparison: {hi_lac} had higher peak Lactate ({res1['patient_id']} max={lac1['max']} vs {res2['patient_id']} max={lac2['max']} mmol/L)."
            )
        elif lac1 or lac2:
            avail_lac = res1["patient_id"] if (lac1 and lac1["available"]) else (res2["patient_id"] if (lac2 and lac2["available"]) else "Neither patient")
            findings.append(f"Lactate Availability Limitation: Only {avail_lac} had Lactate measurements recorded.")

        abn1 = sum(1 for t in trends1.values() if t.get("available") and t["direction"] in ("Increasing", "Decreasing"))
        abn2 = sum(1 for t in trends2.values() if t.get("available") and t["direction"] in ("Increasing", "Decreasing"))
        findings.append(
            f"Dynamic Trend Count: {res1['patient_id']} showed directional shifts in {abn1} tracked variables vs {abn2} in {res2['patient_id']}."
        )
    elif p1_is_sep != p2_is_sep:
        cohort_mode = "Sepsis-Positive vs Non-Sepsis Patient"
        sep_res, non_res = (res1, res2) if p1_is_sep else (res2, res1)
        sep_curve, non_curve = (curve1, curve2) if p1_is_sep else (curve2, curve1)
        sep_t, non_t = (trends1, trends2) if p1_is_sep else (trends2, trends1)

        findings.append(
            f"Sepsis vs Non-Sepsis Probability Separation: Sepsis patient {sep_res['patient_id']} had max/mean probability "
            f"{sep_curve['max_probability']:.4f} / {sep_curve['mean_probability']:.4f} vs Non-Sepsis patient "
            f"{non_res['patient_id']} max/mean {non_curve['max_probability']:.4f} / {non_curve['mean_probability']:.4f}."
        )
        if sep_curve["max_probability"] < threshold:
            findings.append(
                f"False-Negative Signal Detected: Model peak probability for sepsis patient {sep_res['patient_id']} "
                f"({sep_curve['max_probability']:.4f}) stayed below threshold {threshold:.2f}."
            )
        if non_curve["max_probability"] >= threshold:
            findings.append(
                f"False-Positive Signal Detected: Model probability for non-sepsis patient {non_res['patient_id']} "
                f"reached {non_curve['max_probability']:.4f} (>= threshold {threshold:.2f}, {non_curve['predicted_positive_hours']} hrs)."
            )
        shared_vars = [v for v in PRIORITY_TREND_VARIABLES if sep_t.get(v, {}).get("available") and non_t.get(v, {}).get("available")]
        findings.append(f"Shared Observed Priority Variables ({len(shared_vars)}): {', '.join(shared_vars) or 'None'}.")
    else:
        cohort_mode = "Two Non-Sepsis Patients"
        findings.append(
            f"Both patients have 0 SepsisLabel=1 observations. Model max probabilities: "
            f"{res1['patient_id']}={curve1['max_probability']:.4f}, {res2['patient_id']}={curve2['max_probability']:.4f}."
        )
        for c_res, c_crv in ((res1, curve1), (res2, curve2)):
            if c_crv["max_probability"] >= threshold:
                findings.append(
                    f"False-Positive Crossing for {c_res['patient_id']}: Model exceeded threshold {threshold:.2f} "
                    f"for {c_crv['predicted_positive_hours']} hours despite 0 SepsisLabel=1 labels."
                )

    return {
        "cohort_mode": cohort_mode,
        "threshold": threshold,
        "patient1": {"pred": res1, "curve": curve1, "trends": trends1, "window_12h": win1, "shap": shap1, "organs": org1},
        "patient2": {"pred": res2, "curve": curve2, "trends": trends2, "window_12h": win2, "shap": shap2, "organs": org2},
        "overview_df": overview_df,
        "aligned": aligned,
        "similarity_df": sim_df,
        "similarity_math_note": (
            "Std Level Diff (|Δz|) = |Mean(P1) - Mean(P2)| / CohortSD across observed measurements; "
            "Aligned Trend r = Pearson correlation across shared hours; Risk similarity computed on aligned PredictedProbability vectors."
        ),
        "risk_trajectory_similarity": {
            "common_hours": w_len,
            "pearson_r": round(risk_corr, 4) if not np.isnan(risk_corr) else None,
            "mapd": round(risk_mapd, 4) if not np.isnan(risk_mapd) else None,
            "cosine": round(risk_cosine, 4) if not np.isnan(risk_cosine) else None,
        },
        "most_similar_variables": most_similar,
        "most_different_variables": most_different,
        "findings": _append_extended_comparison_findings(
            findings, res1, res2, df1, df2, curve1, curve2, win1, win2, shap1, shap2
        ),
    }


def _append_extended_comparison_findings(
    findings: List[str],
    res1: Dict[str, Any],
    res2: Dict[str, Any],
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    curve1: Dict[str, Any],
    curve2: Dict[str, Any],
    win1: Dict[str, Any],
    win2: Dict[str, Any],
    shap1: Optional[Dict[str, Any]],
    shap2: Optional[Dict[str, Any]],
) -> List[str]:
    """Add missingness pattern, last-12h trajectory, and SHAP similarity comparisons (Section 10)."""
    out = list(findings)
    p1_id, p2_id = res1["patient_id"], res2["patient_id"]

    # Which patient's probability increased more over the stay
    d1, d2 = curve1.get("probability_delta", 0.0), curve2.get("probability_delta", 0.0)
    more_inc_pid = p1_id if d1 >= d2 else p2_id
    out.append(
        f"Net Probability Trajectory Change: {more_inc_pid} had the larger start-to-end increase "
        f"({p1_id}: {d1:+.4f} vs {p2_id}: {d2:+.4f})."
    )

    # Missingness pattern comparison across core vitals & labs
    core_check = ["HR", "MAP", "SBP", "DBP", "O2Sat", "Resp", "Temp", "Lactate", "WBC", "Creatinine", "Bilirubin_total"]
    m1_list, m2_list = [], []
    for c in core_check:
        if c in df1.columns and df1[c].isna().all():
            m1_list.append(c)
        if c in df2.columns and df2[c].isna().all():
            m2_list.append(c)
    p1_miss_pct = round(100.0 * float(df1[[c for c in core_check if c in df1.columns]].isna().mean().mean()), 1)
    p2_miss_pct = round(100.0 * float(df2[[c for c in core_check if c in df2.columns]].isna().mean().mean()), 1)
    out.append(
        f"Missingness Comparison (11 Core Vars): {p1_id} avg missing={p1_miss_pct}% (unmeasured: {', '.join(m1_list) or 'none'}) | "
        f"{p2_id} avg missing={p2_miss_pct}% (unmeasured: {', '.join(m2_list) or 'none'})."
    )

    # Last 12 observed hours comparison
    out.append(
        f"Last 12 Observed Hours: {p1_id} probability went {win1['prob_start']:.3f}->{win1['prob_end']:.3f} ({win1['prob_delta']:+.3f}); "
        f"{p2_id} went {win2['prob_start']:.3f}->{win2['prob_end']:.3f} ({win2['prob_delta']:+.3f})."
    )

    # Top SHAP feature similarity vs difference
    if shap1 and shap2 and not shap1["ranking_df"].empty and not shap2["ranking_df"].empty:
        s1_map = dict(zip(shap1["ranking_df"]["feature"], shap1["ranking_df"]["mean_abs_shap"]))
        s2_map = dict(zip(shap2["ranking_df"]["feature"], shap2["ranking_df"]["mean_abs_shap"]))
        top1_set = set(list(shap1["ranking_df"]["feature"].head(8)))
        top2_set = set(list(shap2["ranking_df"]["feature"].head(8)))
        shared_sh = sorted(top1_set & top2_set, key=lambda f: -(s1_map.get(f, 0) + s2_map.get(f, 0)))
        diff_sh = sorted(top1_set ^ top2_set, key=lambda f: -abs(s1_map.get(f, 0) - s2_map.get(f, 0)))
        out.append(
            f"SHAP Attribution Overlap: Shared top drivers = {', '.join(shared_sh[:4]) or 'none'} | "
            f"Most divergent top drivers = {', '.join(diff_sh[:4]) or 'none'}."
        )
    return out
