"""Batch PSV-to-CSV conversion, validation, and statistical collection for ESTra."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    ALL_COLUMNS,
    CLINICAL_COLUMNS,
    PROCESSED_DIR,
    SPLIT_CONFIG,
    TARGET_COLUMN,
    ensure_project_directories,
    resolve_raw_split_dir,
)


def _first_valid(series: pd.Series) -> float:
    """Return first non-null float value in a series, or NaN if all null."""
    valid = series.dropna()
    return float(valid.iloc[0]) if not valid.empty else float("nan")


def _process_batch(args: tuple[str, list[tuple[str, str, str]]]) -> dict[str, Any]:
    """Convert a batch of PSV files to CSV, validate each round-trip, and collect stats."""
    split_name, items = args
    conversion_rows: list[dict[str, Any]] = []
    patient_rows: list[dict[str, Any]] = []
    col_chunks: dict[str, list[np.ndarray]] = {col: [] for col in ALL_COLUMNS}
    missing_counts: dict[str, int] = {col: 0 for col in ALL_COLUMNS}
    total_rows = 0

    for psv_str, csv_str, patient_id in items:
        psv_path = Path(psv_str)
        csv_path = Path(csv_str)
        try:
            df_psv = pd.read_csv(psv_path, sep="|")
            df_psv.to_csv(csv_path, index=False)
            df_csv = pd.read_csv(csv_path)

            psv_rows, psv_cols = df_psv.shape
            csv_rows, csv_cols = df_csv.shape

            row_match = psv_rows == csv_rows
            col_count_match = psv_cols == csv_cols
            psv_cols_list = list(df_psv.columns)
            csv_cols_list = list(df_csv.columns)
            col_names_match = (psv_cols_list == csv_cols_list) and (
                psv_cols_list == ALL_COLUMNS
            )
            sepsis_match = bool(
                col_names_match and df_psv[TARGET_COLUMN].equals(df_csv[TARGET_COLUMN])
            )
            missing_match = bool(
                row_match and col_count_match and df_psv.isna().equals(df_csv.isna())
            )

            values_match = False
            if row_match and col_count_match and col_names_match and missing_match:
                psv_arr = df_psv.to_numpy(dtype=np.float64)
                csv_arr = df_csv.to_numpy(dtype=np.float64)
                valid_mask = ~np.isnan(psv_arr)
                values_match = bool(
                    np.allclose(
                        psv_arr[valid_mask],
                        csv_arr[valid_mask],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                )

            all_ok = (
                row_match
                and col_count_match
                and col_names_match
                and sepsis_match
                and missing_match
                and values_match
            )
            errors = []
            if not row_match:
                errors.append(f"row mismatch ({psv_rows} vs {csv_rows})")
            if not col_count_match:
                errors.append(f"col count mismatch ({psv_cols} vs {csv_cols})")
            if not col_names_match:
                errors.append("column names/order mismatch")
            if not sepsis_match:
                errors.append("SepsisLabel mismatch")
            if not missing_match:
                errors.append("missing value mask mismatch")
            if not values_match and not errors:
                errors.append("numeric values mismatch")

            conversion_rows.append(
                {
                    "patient_id": patient_id,
                    "dataset": split_name,
                    "raw_file": psv_path.name,
                    "csv_file": csv_path.name,
                    "psv_rows": psv_rows,
                    "csv_rows": csv_rows,
                    "psv_cols": psv_cols,
                    "csv_cols": csv_cols,
                    "columns_match": col_names_match,
                    "sepsis_label_match": sepsis_match,
                    "missing_values_match": missing_match,
                    "values_match": values_match,
                    "status": "SUCCESS" if all_ok else "FAILED",
                    "error_message": "; ".join(errors),
                }
            )

            # Collect statistics from the validated DataFrame
            total_rows += psv_rows
            sepsis_mask = df_psv[TARGET_COLUMN] == 1
            sepsis_pos_obs = int(sepsis_mask.sum())
            sepsis_neg_obs = int((df_psv[TARGET_COLUMN] == 0).sum())
            sepsis_patient = 1 if sepsis_pos_obs > 0 else 0
            first_sepsis_hour = (
                float(df_psv.loc[sepsis_mask, "ICULOS"].iloc[0])
                if sepsis_pos_obs > 0
                else float("nan")
            )

            clinical_missing = int(df_psv[CLINICAL_COLUMNS].isna().sum().sum())
            clinical_cells = psv_rows * len(CLINICAL_COLUMNS)
            clinical_missing_pct = (
                round(100.0 * clinical_missing / clinical_cells, 2)
                if clinical_cells > 0
                else 0.0
            )

            patient_rows.append(
                {
                    "patient_id": patient_id,
                    "dataset": split_name,
                    "observations": psv_rows,
                    "sepsis_positive": sepsis_patient,
                    "sepsis_pos_obs": sepsis_pos_obs,
                    "sepsis_neg_obs": sepsis_neg_obs,
                    "first_sepsis_hour": first_sepsis_hour,
                    "age": _first_valid(df_psv["Age"]),
                    "gender": _first_valid(df_psv["Gender"]),
                    "unit1": _first_valid(df_psv["Unit1"]),
                    "unit2": _first_valid(df_psv["Unit2"]),
                    "hosp_adm_time": _first_valid(df_psv["HospAdmTime"]),
                    "min_iculos": float(df_psv["ICULOS"].min()),
                    "max_iculos": float(df_psv["ICULOS"].max()),
                    "clinical_missing_cells": clinical_missing,
                    "clinical_total_cells": clinical_cells,
                    "clinical_missing_pct": clinical_missing_pct,
                }
            )

            for col in ALL_COLUMNS:
                col_vals = df_psv[col].to_numpy(dtype=np.float64)
                nan_mask = np.isnan(col_vals)
                missing_counts[col] += int(nan_mask.sum())
                non_null = col_vals[~nan_mask]
                if non_null.size > 0:
                    col_chunks[col].append(non_null)

        except Exception as exc:  # noqa: BLE001
            conversion_rows.append(
                {
                    "patient_id": patient_id,
                    "dataset": split_name,
                    "raw_file": psv_path.name,
                    "csv_file": csv_path.name,
                    "psv_rows": -1,
                    "csv_rows": -1,
                    "psv_cols": -1,
                    "csv_cols": -1,
                    "columns_match": False,
                    "sepsis_label_match": False,
                    "missing_values_match": False,
                    "values_match": False,
                    "status": "FAILED",
                    "error_message": str(exc),
                }
            )

    compact_non_null = {
        col: (np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64))
        for col, chunks in col_chunks.items()
    }

    return {
        "split_name": split_name,
        "conversion_rows": conversion_rows,
        "patient_rows": patient_rows,
        "missing_counts": missing_counts,
        "total_rows": total_rows,
        "non_null": compact_non_null,
    }


def _chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def run_conversion_and_validation(
    batch_size: int = 500, max_workers: int | None = None
) -> dict[str, Any]:
    """Convert all raw PSV files to CSV in parallel, validate, and return collected data."""
    ensure_project_directories()
    start_time = time.perf_counter()

    tasks: list[tuple[str, list[tuple[str, str, str]]]] = []
    raw_file_counts: dict[str, int] = {}
    raw_patient_ids: dict[str, set[str]] = {}

    for split_name, cfg in SPLIT_CONFIG.items():
        raw_split_dir = resolve_raw_split_dir(split_name)
        proc_split_dir = PROCESSED_DIR / cfg["processed_folder"]

        psv_files = sorted(raw_split_dir.glob("*.psv"))
        raw_file_counts[split_name] = len(psv_files)
        raw_patient_ids[split_name] = {p.stem for p in psv_files}

        file_items = [
            (str(p), str(proc_split_dir / f"{p.stem}.csv"), p.stem)
            for p in psv_files
        ]
        for chunk in _chunk_list(file_items, batch_size):
            tasks.append((split_name, chunk))

    conversion_rows: list[dict[str, Any]] = []
    patient_rows: list[dict[str, Any]] = []
    split_total_rows: dict[str, int] = {split: 0 for split in SPLIT_CONFIG}
    split_missing: dict[str, dict[str, int]] = {
        split: {col: 0 for col in ALL_COLUMNS} for split in SPLIT_CONFIG
    }
    split_non_null: dict[str, dict[str, list[np.ndarray]]] = {
        split: {col: [] for col in ALL_COLUMNS} for split in SPLIT_CONFIG
    }

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_process_batch, task) for task in tasks]
        for future in as_completed(futures):
            res = future.result()
            split = res["split_name"]
            conversion_rows.extend(res["conversion_rows"])
            patient_rows.extend(res["patient_rows"])
            split_total_rows[split] += res["total_rows"]
            for col in ALL_COLUMNS:
                split_missing[split][col] += res["missing_counts"][col]
                arr = res["non_null"][col]
                if arr.size > 0:
                    split_non_null[split][col].append(arr)

    conversion_df = pd.DataFrame(conversion_rows).sort_values(
        ["dataset", "patient_id"], ignore_index=True
    )
    patient_df = pd.DataFrame(patient_rows).sort_values(
        ["dataset", "patient_id"], ignore_index=True
    )

    # Verify processed CSV counts and patient IDs on disk
    csv_file_counts: dict[str, int] = {}
    csv_patient_ids: dict[str, set[str]] = {}
    for split_name, cfg in SPLIT_CONFIG.items():
        proc_split_dir = PROCESSED_DIR / cfg["processed_folder"]
        csv_files = sorted(proc_split_dir.glob("*.csv"))
        csv_file_counts[split_name] = len(csv_files)
        csv_patient_ids[split_name] = {p.stem for p in csv_files}

    merged_non_null: dict[str, dict[str, np.ndarray]] = {}
    for split in SPLIT_CONFIG:
        merged_non_null[split] = {
            col: (
                np.concatenate(split_non_null[split][col])
                if split_non_null[split][col]
                else np.empty(0, dtype=np.float64)
            )
            for col in ALL_COLUMNS
        }

    elapsed = time.perf_counter() - start_time

    return {
        "elapsed_seconds": elapsed,
        "raw_file_counts": raw_file_counts,
        "csv_file_counts": csv_file_counts,
        "raw_patient_ids": raw_patient_ids,
        "csv_patient_ids": csv_patient_ids,
        "conversion_df": conversion_df,
        "patient_df": patient_df,
        "split_total_rows": split_total_rows,
        "split_missing": split_missing,
        "split_non_null": merged_non_null,
    }
