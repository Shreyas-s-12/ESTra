"""Dataset-level summaries, availability checks, and patient index management."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from backend.data_loader import (
    PREPROCESSED_SPLIT_DIRS,
    SPLIT_FOLDER_SOURCES,
    discover_datasets,
    list_patient_ids,
    list_preprocessed_patient_ids,
    load_patient_df,
    load_preprocessed_patient_df,
    load_split_folder_patient_df,
    resolve_dataset_source,
)
from backend.utils import get_logger
from config import (
    CLINICAL_COLUMNS,
    CONFUSION_MATRIX_PNG,
    EVALUATION_METRICS_CSV,
    EVALUATION_METRICS_JSON,
    EXISTING_CLINICAL_SUMMARY_CSV,
    EXISTING_DATASET_SUMMARY_CSV,
    EXISTING_PATIENT_SUMMARY_CSV,
    FEATURE_IMPORTANCE_PNG,
    FEATURE_NAMES_PATH,
    IMPUTER_PATH,
    MODEL_EVAL_REPORT_TXT,
    MODEL_METADATA_PATH,
    PATIENT_SPLITS_PATH,
    PR_CURVE_PNG,
    PREPROCESSED_SPLITS_CACHE_PATH,
    PREPROCESSING_META_PATH,
    PREPROCESSING_PIPELINE_PATH,
    ROC_CURVE_PNG,
    SCALER_PATH,
    SPLIT_ASSIGNMENTS_CSV,
    TARGET_COLUMN,
    XGBOOST_MODEL_PATH,
    XGBOOST_NATIVE_PATH,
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


def get_preprocessed_dataset_status() -> Dict[str, Any]:
    """Verify 70:30 split folders, preprocessed split CSVs, and saved imputer/scaler artifacts on disk."""
    counts = {
        label: len(list(folder.glob("*.csv"))) if folder.is_dir() else 0
        for label, folder in PREPROCESSED_SPLIT_DIRS.items()
    }
    split_folder_counts = {
        label: sum(len(list(f.glob("*.csv"))) if f.is_dir() else 0 for _, _, f in srcs)
        for label, srcs in SPLIT_FOLDER_SOURCES.items()
    }
    total_files = sum(counts.values())
    artifacts_ok = all(
        p.is_file()
        for p in (
            IMPUTER_PATH,
            SCALER_PATH,
            FEATURE_NAMES_PATH,
            PREPROCESSING_META_PATH,
            PREPROCESSING_PIPELINE_PATH,
            PREPROCESSED_SPLITS_CACHE_PATH,
            SPLIT_ASSIGNMENTS_CSV,
        )
    )
    return {
        "available": artifacts_ok and (total_files > 0 or sum(split_folder_counts.values()) > 0),
        "counts": counts,
        "split_folder_counts": split_folder_counts,
        "total_files": total_files,
        "artifacts_ok": artifacts_ok,
    }


def filter_preprocessed_patient_index(
    split_label: str = "All Preprocessed Training Data",
    search_query: str = "",
    sepsis_filter: str = "All",
) -> pd.DataFrame:
    """Return patient index for 70:30 preprocessed CSVs verified against files on disk (never raw)."""
    spec = resolve_dataset_source("Preprocessed Dataset", split_label)
    searched_paths = [str(folder) for _, _, folder in spec["sources"]]
    disk_ids = set(list_preprocessed_patient_ids(split_label))
    if not disk_ids:
        raise FileNotFoundError(
            f"Preprocessing required: 0 preprocessed CSV files found in {', '.join(searched_paths)}."
        )

    split_file = SPLIT_ASSIGNMENTS_CSV if SPLIT_ASSIGNMENTS_CSV.is_file() else PATIENT_SPLITS_PATH
    if split_file.is_file():
        df = pd.read_csv(split_file)
        if spec["split_filter"] is not None:
            df = df[df["split"] == spec["split_filter"]].copy()
        if spec["dataset_filter"] is not None:
            df = df[df["dataset"] == spec["dataset_filter"]].copy()
        df = df[df["patient_id"].isin(disk_ids)].copy()
        df["preprocessed_split"] = df["split"].map({"train": "Training", "test": "Testing"})
    else:
        df = pd.DataFrame({"patient_id": sorted(disk_ids), "preprocessed_split": split_label})

    if sepsis_filter == "Sepsis-Positive" and "sepsis_positive" in df.columns:
        df = df[df["sepsis_positive"] == 1]
    elif sepsis_filter == "Non-Sepsis" and "sepsis_positive" in df.columns:
        df = df[df["sepsis_positive"] == 0]

    if search_query.strip():
        q = search_query.strip().lower()
        df = df[df["patient_id"].astype(str).str.lower().str.contains(q, na=False)]

    if "patient_id" in df.columns and not df.empty:
        df = df.sort_values("patient_id")
    return df.reset_index(drop=True)


def filter_split_folder_index(
    selection_label: str,
    search_query: str = "",
    sepsis_filter: str = "All",
) -> pd.DataFrame:
    """Return patient index for Raw A/B or dataset/splits/{training,testing}/{A,B} selections."""
    if selection_label in ("Raw Training Set A", "Original Training Set A", "Training Set A"):
        return filter_patient_index("Training Set A", search_query, sepsis_filter)
    if selection_label in ("Raw Training Set B", "Original Training Set B", "Training Set B"):
        return filter_patient_index("Training Set B", search_query, sepsis_filter)

    spec = resolve_dataset_source("Raw Dataset", selection_label)
    sources = spec["sources"]
    disk_ids: set[str] = set()
    searched = []
    for _, _, folder in sources:
        searched.append(str(folder))
        if folder and folder.is_dir():
            disk_ids.update(p.stem for p in folder.glob("*.csv"))
    if not disk_ids:
        raise FileNotFoundError(
            f"No split CSV files found for '{selection_label}' in {', '.join(searched)}."
        )

    split_file = SPLIT_ASSIGNMENTS_CSV if SPLIT_ASSIGNMENTS_CSV.is_file() else PATIENT_SPLITS_PATH
    if split_file.is_file():
        df = pd.read_csv(split_file)
        df = df[df["patient_id"].isin(disk_ids)].copy()
    else:
        df = get_patient_index()
        df = df[df["patient_id"].isin(disk_ids)].copy()

    if "split" in df.columns:
        df["split_label"] = df["split"].map({"train": "Training", "test": "Testing"})

    if sepsis_filter == "Sepsis-Positive" and "sepsis_positive" in df.columns:
        df = df[df["sepsis_positive"] == 1]
    elif sepsis_filter == "Non-Sepsis" and "sepsis_positive" in df.columns:
        df = df[df["sepsis_positive"] == 0]

    if search_query.strip():
        q = search_query.strip().lower()
        df = df[df["patient_id"].astype(str).str.lower().str.contains(q, na=False)]

    if "patient_id" in df.columns and not df.empty:
        df = df.sort_values("patient_id")
    return df.reset_index(drop=True)


def load_paginated_split_rows(
    selection_label: str,
    patient_ids: Optional[List[str]] = None,
    max_patients: int = 25,
) -> pd.DataFrame:
    """Load up to `max_patients` hourly rows from Original A/B or dataset/splits/ folders."""
    idx_df = filter_split_folder_index(selection_label)
    ids = patient_ids if patient_ids is not None else idx_df["patient_id"].astype(str).tolist()
    selected = ids[:max_patients]
    if not selected:
        return pd.DataFrame()
    frames = [load_split_folder_patient_df(selection_label, pid) for pid in selected]
    return pd.concat(frames, ignore_index=True)


def get_system_status_checks() -> Dict[str, Any]:
    """Perform genuine backend artifact, deserialization, and schema verification checks."""
    from backend.xgboost_model import get_centralized_model_status

    ds_status = get_dataset_status()
    dataset_connected = bool(ds_status.get("available"))

    prep_st = get_preprocessed_dataset_status()
    prep_verified = False
    prep_meta: Dict[str, Any] = {}
    if prep_st["artifacts_ok"]:
        try:
            prep_pipeline = joblib.load(PREPROCESSING_PIPELINE_PATH)
            _ = joblib.load(IMPUTER_PATH)
            _ = joblib.load(SCALER_PATH)
            with open(PREPROCESSING_META_PATH, "r", encoding="utf-8") as fh:
                prep_meta = json.load(fh)
            ver = prep_meta.get("verification", {})
            prep_verified = (
                bool(getattr(prep_pipeline, "is_fitted", False))
                and bool(ver.get("passed"))
                and int(ver.get("post_nan_count", -1)) == 0
                and int(ver.get("post_inf_count", -1)) == 0
            )
        except Exception:  # noqa: BLE001
            prep_verified = False

    model_status_info = get_centralized_model_status()
    model_verified = bool(model_status_info["verified"])
    model_meta = dict(model_status_info.get("model_metadata") or {})

    eval_completed = False
    eval_metrics: Dict[str, Any] = {}
    if (
        EVALUATION_METRICS_JSON.is_file()
        and EVALUATION_METRICS_CSV.is_file()
        and MODEL_EVAL_REPORT_TXT.is_file()
        and all(
            p.is_file()
            for p in (CONFUSION_MATRIX_PNG, ROC_CURVE_PNG, PR_CURVE_PNG, FEATURE_IMPORTANCE_PNG)
        )
    ):
        try:
            with open(EVALUATION_METRICS_JSON, "r", encoding="utf-8") as fh:
                eval_metrics = json.load(fh)
            eval_completed = "auroc" in eval_metrics and "test_observations" in eval_metrics
        except Exception:  # noqa: BLE001
            eval_completed = False

    return {
        "dataset_connected": dataset_connected,
        "preprocessing_verified": prep_verified,
        "model_trained": model_verified,
        "model_status": model_status_info["status"],
        "model_status_info": model_status_info,
        "evaluation_completed": eval_completed,
        "prediction_ready": model_verified,
        "dataset_status": ds_status,
        "preprocessing_status": prep_st,
        "model_metadata": model_meta,
        "evaluation_metrics": eval_metrics,
    }


def load_paginated_preprocessed_rows(
    split_label: str,
    patient_ids: Optional[List[str]] = None,
    max_patients: int = 25,
) -> pd.DataFrame:
    """Load controlled multi-patient hourly rows from preprocessed CSVs."""
    ids = (
        patient_ids
        if patient_ids is not None
        else filter_preprocessed_patient_index(split_label)["patient_id"].astype(str).tolist()
    )
    selected_ids = ids[:max_patients]
    if not selected_ids:
        return pd.DataFrame()
    frames = [load_preprocessed_patient_df(split_label, pid) for pid in selected_ids]
    return pd.concat(frames, ignore_index=True)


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
