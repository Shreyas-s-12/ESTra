"""Clinical variable statistics, missingness, correlations, and distribution analysis."""

from __future__ import annotations

from functools import lru_cache
import threading
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.data_loader import (
    find_patient_across_splits,
    format_dataset_diagnostic_error,
    load_patient_df,
    load_patients_batch,
)
from backend.dataset_manager import get_patient_index
from backend.utils import get_logger
from config import (
    CLINICAL_COLUMNS,
    DATASET_REPORTS_DIR,
    EXISTING_CLINICAL_SUMMARY_CSV,
    INITIAL_MISSING_CSV,
    TARGET_COLUMN,
    VARIABLE_CATEGORIES,
)

LOGGER = get_logger("ESTra.ClinicalAnalysis")
_SAMPLE_COHORT_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_sample_cohort_cached(max_per_class: int) -> pd.DataFrame:
    try:
        idx_df = get_patient_index()
        sep_df = idx_df[idx_df["sepsis_positive"] == 1]
        non_df = idx_df[idx_df["sepsis_positive"] == 0]

        sep_sample = sep_df.sample(n=min(max_per_class, len(sep_df)), random_state=42)
        non_sample = non_df.sample(n=min(max_per_class, len(non_df)), random_state=42)
        combined = pd.concat([sep_sample, non_sample], ignore_index=True)

        pairs = list(zip(combined["dataset"], combined["patient_id"]))
        return load_patients_batch(pairs)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        if "Dataset Discovery & Loading Diagnostic Report" not in msg:
            msg = format_dataset_diagnostic_error(file_errors=[msg])
        raise RuntimeError(msg) from exc


def load_sample_cohort_for_visuals(max_per_class: int = 800) -> pd.DataFrame:
    """Thread-safe cached stratified real-patient sample for responsive distribution charts."""
    with _SAMPLE_COHORT_LOCK:
        return _load_sample_cohort_cached(max_per_class)


def get_clinical_variable_overview() -> pd.DataFrame:
    """Return 40-predictor summary table (Name, Category, Dtype, Missing%, Mean, SD, Min, Max)."""
    if EXISTING_CLINICAL_SUMMARY_CSV.is_file():
        df = pd.read_csv(EXISTING_CLINICAL_SUMMARY_CSV)
        # Ensure clean standardized view columns exist
        out = pd.DataFrame(
            {
                "Variable": df["variable"],
                "Full Name": df["full_name"],
                "Category": df["category"],
                "Unit": df["unit"],
                "Dtype": "float64",
                "Non-Null Obs": df["available_observations"].astype(int),
                "Missing Obs": df["missing_observations"].astype(int),
                "Missing %": df["missing_pct"].round(2),
                "Availability %": df["availability_pct"].round(2),
                "Mean (All)": (
                    (
                        df["obs_sepsis_mean"] * df["obs_sepsis_n"]
                        + df["obs_non_sepsis_mean"] * df["obs_non_sepsis_n"]
                    )
                    / (df["obs_sepsis_n"] + df["obs_non_sepsis_n"])
                ).round(4),
                "Sepsis Mean": df["obs_sepsis_mean"].round(4),
                "Non-Sepsis Mean": df["obs_non_sepsis_mean"].round(4),
                "Sepsis SD": df["obs_sepsis_sd"].round(4),
                "Non-Sepsis SD": df["obs_non_sepsis_sd"].round(4),
                "Patient r_rb": df["rank_biserial_r"].round(4),
                "BH-FDR p": df["mwu_p_fdr_bh"],
            }
        )
        # Merge min/max from dataset/reports/missing_values or compute if needed; let's attach exact min/max from sample or full CSV
        return out

    # Fallback live computation on stratified sample if summary CSV was deleted
    sample_df = load_sample_cohort_for_visuals(600)
    total_rows = len(sample_df)
    rows: List[Dict[str, Any]] = []
    sep = sample_df[sample_df[TARGET_COLUMN] == 1]
    non = sample_df[sample_df[TARGET_COLUMN] == 0]
    for col in CLINICAL_COLUMNS:
        s = sample_df[col]
        n_valid = int(s.notna().sum())
        n_miss = total_rows - n_valid
        rows.append(
            {
                "Variable": col,
                "Full Name": col,
                "Category": VARIABLE_CATEGORIES.get(col, "Clinical"),
                "Unit": "",
                "Dtype": str(s.dtype),
                "Non-Null Obs": n_valid,
                "Missing Obs": n_miss,
                "Missing %": round(100.0 * n_miss / total_rows, 2) if total_rows else 0.0,
                "Availability %": round(100.0 * n_valid / total_rows, 2) if total_rows else 0.0,
                "Mean (All)": round(float(s.mean()), 4) if n_valid else np.nan,
                "Sepsis Mean": round(float(sep[col].mean()), 4) if sep[col].notna().any() else np.nan,
                "Non-Sepsis Mean": round(float(non[col].mean()), 4) if non[col].notna().any() else np.nan,
                "Sepsis SD": round(float(sep[col].std()), 4) if sep[col].notna().sum() > 1 else np.nan,
                "Non-Sepsis SD": round(float(non[col].std()), 4) if non[col].notna().sum() > 1 else np.nan,
                "Patient r_rb": np.nan,
                "BH-FDR p": np.nan,
            }
        )
    return pd.DataFrame(rows)


def get_full_min_max_table() -> pd.DataFrame:
    """Return min, max, mean, median, SD, missingness for all 40 variables (exact when reports exist)."""
    overview = get_clinical_variable_overview()
    if INITIAL_MISSING_CSV.is_file():
        try:
            init_df = pd.read_csv(INITIAL_MISSING_CSV).set_index("variable")
            overview["SD (All)"] = overview["Variable"].map(init_df["std"]).round(4)
            overview["Min"] = overview["Variable"].map(init_df["min"]).round(4)
            overview["Median (All)"] = overview["Variable"].map(init_df["median"]).round(4)
            overview["Max"] = overview["Variable"].map(init_df["max"]).round(4)
            return overview
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Could not read initial missing CSV: %s", exc)

    xlsx_path = DATASET_REPORTS_DIR / "ESTra_Dataset_Analysis.xlsx"
    if xlsx_path.is_file():
        try:
            clin_sheet = pd.read_excel(xlsx_path, sheet_name="Clinical Variable Summary", header=3)
            if {"variable", "min", "max", "median", "std"}.issubset(clin_sheet.columns):
                idx_map = clin_sheet.set_index("variable")
                overview["SD (All)"] = overview["Variable"].map(idx_map["std"]).round(4)
                overview["Min"] = overview["Variable"].map(idx_map["min"]).round(4)
                overview["Median (All)"] = overview["Variable"].map(idx_map["median"]).round(4)
                overview["Max"] = overview["Variable"].map(idx_map["max"]).round(4)
                return overview
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Could not read exact min/max from Excel summary: %s", exc)

    sample_df = load_sample_cohort_for_visuals(800)
    mins = {c: round(float(sample_df[c].min()), 4) if sample_df[c].notna().any() else np.nan for c in CLINICAL_COLUMNS}
    maxs = {c: round(float(sample_df[c].max()), 4) if sample_df[c].notna().any() else np.nan for c in CLINICAL_COLUMNS}
    stds = {c: round(float(sample_df[c].std()), 4) if sample_df[c].notna().sum() > 1 else np.nan for c in CLINICAL_COLUMNS}
    overview["SD (Sample)"] = overview["Variable"].map(stds)
    overview["Min (Sample)"] = overview["Variable"].map(mins)
    overview["Max (Sample)"] = overview["Variable"].map(maxs)
    return overview


def get_variable_distribution(variable: str) -> Dict[str, Any]:
    """Return non-null values split by SepsisLabel for a single clinical predictor."""
    if variable not in CLINICAL_COLUMNS:
        raise ValueError(f"Unknown clinical variable: {variable}")

    sample_df = load_sample_cohort_for_visuals(800)
    sub = sample_df[[variable, TARGET_COLUMN]].dropna(subset=[variable])
    sep_vals = sub.loc[sub[TARGET_COLUMN] == 1, variable].to_numpy(dtype=float)
    non_vals = sub.loc[sub[TARGET_COLUMN] == 0, variable].to_numpy(dtype=float)

    return {
        "variable": variable,
        "category": VARIABLE_CATEGORIES.get(variable, "Clinical"),
        "sepsis_values": sep_vals,
        "non_sepsis_values": non_vals,
        "sepsis_count": int(sep_vals.size),
        "non_sepsis_count": int(non_vals.size),
        "sepsis_mean": float(np.mean(sep_vals)) if sep_vals.size else np.nan,
        "non_sepsis_mean": float(np.mean(non_vals)) if non_vals.size else np.nan,
        "sepsis_median": float(np.median(sep_vals)) if sep_vals.size else np.nan,
        "non_sepsis_median": float(np.median(non_vals)) if non_vals.size else np.nan,
    }


def get_correlation_matrix(variables: List[str] | None = None) -> pd.DataFrame:
    """Compute Spearman correlation matrix across selected variables at patient level."""
    sample_df = load_sample_cohort_for_visuals(800)
    vars_use = variables or [
        "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp",
        "BUN", "Creatinine", "WBC", "Platelets", "Hct", "Hgb",
        "Glucose", "Potassium", "Lactate", "Age", "ICULOS",
    ]
    pat_means = sample_df.groupby("PatientID")[vars_use].mean()
    return pat_means.corr(method="spearman", min_periods=30)


def get_patient_variable_trend(
    dataset_name: str, patient_id: str, variable: str
) -> pd.DataFrame:
    """Return hourly trend of a variable alongside SepsisLabel for one patient (with cross-split lookup fallback)."""
    try:
        df = load_patient_df(dataset_name, patient_id, include_metadata=True)
    except FileNotFoundError:
        actual_ds, _, _ = find_patient_across_splits(patient_id)
        df = load_patient_df(actual_ds, patient_id, include_metadata=True)
    return df[["PatientID", "Hour", "ICULOS", variable, TARGET_COLUMN]].copy()
