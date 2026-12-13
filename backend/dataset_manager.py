"""Dataset-level summaries, availability checks, and patient index management."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.data_loader import (
    discover_datasets,
    list_patient_ids,
    load_patient_df,
)
from backend.utils import get_logger
from config import (
    CLINICAL_COLUMNS,
    EXISTING_CLINICAL_SUMMARY_CSV,
    EXISTING_DATASET_SUMMARY_CSV,
    EXISTING_PATIENT_SUMMARY_CSV,
    TARGET_COLUMN,
)

LOGGER = get_logger("ESTra.DatasetManager")


def get_dataset_status() -> Dict[str, Any]:
    """Return live file-system status for Training Set A and Training Set B."""
    info = discover_datasets()
    set_a_ok = bool(info["Training Set A"]["available"])
    set_b_ok = bool(info["Training Set B"]["available"])
    total_csv = int(info["Training Set A"]["csv_count"]) + int(info["Training Set B"]["csv_count"])
    total_psv = int(info["Training Set A"]["psv_count"]) + int(info["Training Set B"]["psv_count"])
    return {
        "available": set_a_ok or set_b_ok,
        "set_a_available": set_a_ok,
        "set_b_available": set_b_ok,
        "set_a_csv_count": int(info["Training Set A"]["csv_count"]),
        "set_b_csv_count": int(info["Training Set B"]["csv_count"]),
        "set_a_psv_count": int(info["Training Set A"]["psv_count"]),
        "set_b_psv_count": int(info["Training Set B"]["psv_count"]),
        "total_csv_count": total_csv,
        "total_psv_count": total_psv,
        "details": info,
    }


def _summarize_patient_file(args: tuple[str, str]) -> Dict[str, Any]:
    split_name, pid = args
    df = load_patient_df(split_name, pid, include_metadata=False)
    n_obs = len(df)
    pos_obs = int((df[TARGET_COLUMN] == 1).sum())
    neg_obs = int((df[TARGET_COLUMN] == 0).sum())
    clin_miss = int(df[CLINICAL_COLUMNS].isna().sum().sum())
    clin_total = n_obs * len(CLINICAL_COLUMNS)
    age_s = df["Age"].dropna()
    gender_s = df["Gender"].dropna()
    return {
        "patient_id": pid,
        "dataset": split_name,
        "observations": n_obs,
        "sepsis_positive": 1 if pos_obs > 0 else 0,
        "sepsis_pos_obs": pos_obs,
        "sepsis_neg_obs": neg_obs,
        "age": float(age_s.iloc[0]) if not age_s.empty else np.nan,
        "gender": float(gender_s.iloc[0]) if not gender_s.empty else np.nan,
        "clinical_missing_cells": clin_miss,
        "clinical_total_cells": clin_total,
        "clinical_missing_pct": round(100.0 * clin_miss / clin_total, 2) if clin_total else 0.0,
    }


@lru_cache(maxsize=1)
def get_patient_index() -> pd.DataFrame:
    """Return patient-level index across Training Set A and B verified against disk counts."""
    status = get_dataset_status()
    if not status["available"]:
        raise FileNotFoundError(
            "No processed CSV or raw PSV patient files were found under dataset/."
        )

    expected_a = status["set_a_csv_count"] or status["set_a_psv_count"]
    expected_b = status["set_b_csv_count"] or status["set_b_psv_count"]

    if EXISTING_PATIENT_SUMMARY_CSV.is_file():
        df = pd.read_csv(EXISTING_PATIENT_SUMMARY_CSV)
        cnt_a = int((df["dataset"] == "Training Set A").sum())
        cnt_b = int((df["dataset"] == "Training Set B").sum())
        if cnt_a == expected_a and cnt_b == expected_b:
            return df

    LOGGER.info("Computing live patient index from patient files on disk...")
    pairs: List[tuple[str, str]] = []
    for split_name in ("Training Set A", "Training Set B"):
        for pid in list_patient_ids(split_name):
            pairs.append((split_name, pid))

    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(_summarize_patient_file, pairs))
    return pd.DataFrame(rows)


def filter_patient_index(
    dataset_name: str = "All",
    search_query: str = "",
    sepsis_filter: str = "All",
) -> pd.DataFrame:
    """Filter the patient index by split, Patient ID substring, and Sepsis status."""
    df = get_patient_index()
    if dataset_name in ("Training Set A", "Training Set B"):
        df = df[df["dataset"] == dataset_name]
    if sepsis_filter == "Sepsis-Positive":
        df = df[df["sepsis_positive"] == 1]
    elif sepsis_filter == "Non-Sepsis":
        df = df[df["sepsis_positive"] == 0]
    if search_query.strip():
        q = search_query.strip().lower()
        df = df[df["patient_id"].astype(str).str.lower().str.contains(q, na=False)]
    return df.reset_index(drop=True)


def get_dashboard_overview() -> Dict[str, Any]:
    """Compute real dataset overview metrics and chart arrays for the Overview Dashboard."""
    status = get_dataset_status()
    if not status["available"]:
        return {"available": False, "status": status}

    patient_df = get_patient_index()
    set_a = patient_df[patient_df["dataset"] == "Training Set A"]
    set_b = patient_df[patient_df["dataset"] == "Training Set B"]

    total_patients = int(len(patient_df))
    set_a_patients = int(len(set_a))
    set_b_patients = int(len(set_b))
    sepsis_pos_patients = int((patient_df["sepsis_positive"] == 1).sum())
    non_sepsis_patients = int((patient_df["sepsis_positive"] == 0).sum())

    total_obs = int(patient_df["observations"].sum())
    sepsis_pos_obs = int(patient_df["sepsis_pos_obs"].sum())
    non_sepsis_obs = int(patient_df["sepsis_neg_obs"].sum())

    # Load verified missingness / clinical summary if present on disk
    clinical_df = None
    if EXISTING_CLINICAL_SUMMARY_CSV.is_file():
        clinical_df = pd.read_csv(EXISTING_CLINICAL_SUMMARY_CSV)

    # Sample up to 600 patients across A and B for quick vital-sign overview distribution if needed
    return {
        "available": True,
        "status": status,
        "total_patients": total_patients,
        "set_a_patients": set_a_patients,
        "set_b_patients": set_b_patients,
        "total_clinical_variables": len(CLINICAL_COLUMNS),
        "sepsis_positive_patients": sepsis_pos_patients,
        "non_sepsis_patients": non_sepsis_patients,
        "sepsis_positive_pct": round(100.0 * sepsis_pos_patients / total_patients, 2) if total_patients else 0.0,
        "total_observations": total_obs,
        "sepsis_positive_obs": sepsis_pos_obs,
        "non_sepsis_obs": non_sepsis_obs,
        "set_a_sepsis_patients": int((set_a["sepsis_positive"] == 1).sum()),
        "set_a_non_sepsis_patients": int((set_a["sepsis_positive"] == 0).sum()),
        "set_b_sepsis_patients": int((set_b["sepsis_positive"] == 1).sum()),
        "set_b_non_sepsis_patients": int((set_b["sepsis_positive"] == 0).sum()),
        "obs_per_patient": patient_df["observations"].to_numpy(),
        "mean_obs": round(float(patient_df["observations"].mean()), 2),
        "median_obs": float(patient_df["observations"].median()),
        "min_obs": int(patient_df["observations"].min()),
        "max_obs": int(patient_df["observations"].max()),
        "clinical_summary_df": clinical_df,
        "dataset_summary_df": (
            pd.read_csv(EXISTING_DATASET_SUMMARY_CSV)
            if EXISTING_DATASET_SUMMARY_CSV.is_file()
            else None
        ),
    }


def get_patient_inspection_summary(df_patient: pd.DataFrame) -> Dict[str, Any]:
    """Compute inspection summary for a single loaded patient DataFrame."""
    n_obs = len(df_patient)
    pid = str(df_patient["PatientID"].iloc[0]) if "PatientID" in df_patient.columns else "Unknown"
    dataset = str(df_patient["Dataset"].iloc[0]) if "Dataset" in df_patient.columns else "Unknown"
    clin_df = df_patient[CLINICAL_COLUMNS]
    available_vars = int((clin_df.notna().sum(axis=0) > 0).sum())
    missing_cells = int(clin_df.isna().sum().sum())
    total_cells = n_obs * len(CLINICAL_COLUMNS)
    pos_obs = int((df_patient[TARGET_COLUMN] == 1).sum())
    neg_obs = int((df_patient[TARGET_COLUMN] == 0).sum())
    return {
        "patient_id": pid,
        "dataset": dataset,
        "total_observations": n_obs,
        "available_clinical_variables": available_vars,
        "total_clinical_variables": len(CLINICAL_COLUMNS),
        "missing_cells": missing_cells,
        "total_cells": total_cells,
        "missing_pct": round(100.0 * missing_cells / total_cells, 2) if total_cells else 0.0,
        "sepsis_pos_obs": pos_obs,
        "sepsis_neg_obs": neg_obs,
        "sepsis_positive_patient": pos_obs > 0,
    }


def load_paginated_dataset_rows(
    dataset_name: str,
    patient_ids: Optional[List[str]] = None,
    max_patients: int = 25,
) -> pd.DataFrame:
    """Load controlled multi-patient hourly rows for spreadsheet browsing without freezing."""
    ids = patient_ids if patient_ids is not None else list_patient_ids(dataset_name)
    selected_ids = ids[:max_patients]
    if not selected_ids:
        return pd.DataFrame()
    frames = [load_patient_df(dataset_name, pid, include_metadata=True) for pid in selected_ids]
    return pd.concat(frames, ignore_index=True)
