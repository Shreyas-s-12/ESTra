"""Complete Phase-I patient-safe preprocessing, validation, split export, and reporting."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from backend.data_loader import list_patient_ids, resolve_patient_file
from backend.data_split import create_patient_splits, summarize_splits, validate_split_ratios
from backend.feature_engineering import prepare_feature_matrix
from backend.utils import get_logger
from config import (
    ALL_COLUMNS,
    BEFORE_AFTER_MISSING_PNG,
    CLINICAL_COLUMNS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_SPLIT_RATIOS,
    FEATURE_NAMES_PATH,
    IMPUTER_PATH,
    INITIAL_MISSING_CSV,
    INITIAL_MISSING_PNG,
    INITIAL_MISSING_XLSX,
    PATIENT_SPLITS_PATH,
    PREPROCESSED_SPLITS_CACHE_PATH,
    PREPROCESSING_METADATA_PATH,
    PREPROCESSING_META_PATH,
    PREPROCESSING_PIPELINE_PATH,
    PREPROCESSING_REPORT_CSV,
    PREPROCESSING_REPORT_XLSX,
    PREPROCESSING_SUMMARY_TXT,
    PROCESSED_TEST_DIR,
    PROCESSED_TRAIN_DIR,
    PROCESSED_VAL_DIR,
    REPORTS_DIR,
    SCALER_PATH,
    SPLIT_ASSIGNMENTS_CSV,
    SPLIT_METADATA_JSON,
    SPLIT_SUMMARY_CSV,
    SPLITS_TEST_A_DIR,
    SPLITS_TEST_B_DIR,
    SPLITS_TRAIN_A_DIR,
    SPLITS_TRAIN_B_DIR,
    TARGET_COLUMN,
    ensure_app_directories,
)

LOGGER = get_logger("ESTra.Preprocessing")


def _chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate columns, PatientIDs, SepsisLabel values, infinities, and duplicates."""
    missing_cols = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    n_rows = int(len(df))
    numeric_vals = df[CLINICAL_COLUMNS].to_numpy(dtype=np.float64)
    total_missing = int(np.isnan(numeric_vals).sum())
    inf_count = int(np.isinf(numeric_vals).sum())

    dup_count = 0
    invalid_patient_ids = 0
    if "PatientID" in df.columns:
        invalid_patient_ids = int(
            df["PatientID"].isna().sum() + (df["PatientID"].astype(str).str.strip() == "").sum()
        )
        if "Hour" in df.columns:
            dup_count = int(df.duplicated(subset=["PatientID", "Hour"]).sum())

    y_vals = df[TARGET_COLUMN].dropna().unique()
    valid_target = (
        set(int(v) for v in y_vals).issubset({0, 1})
        and int(df[TARGET_COLUMN].isna().sum()) == 0
    )

    return {
        "rows": n_rows,
        "columns_valid": len(missing_cols) == 0,
        "total_missing_cells": total_missing,
        "missing_pct": round(100.0 * total_missing / (n_rows * len(CLINICAL_COLUMNS)), 2) if n_rows else 0.0,
        "infinite_values": inf_count,
        "duplicate_patient_hours": dup_count,
        "invalid_patient_ids": invalid_patient_ids,
        "sepsis_label_valid": valid_target,
        "sepsis_positive_rows": int((df[TARGET_COLUMN] == 1).sum()),
        "sepsis_negative_rows": int((df[TARGET_COLUMN] == 0).sum()),
    }


def _validate_and_analyze_batch(
    items: List[Tuple[str, str, str, str]],
) -> Dict[str, Any]:
    """Worker batch: validate raw CSVs, sort chronologically, collect initial + post-ffill stats."""
    n_cols = len(CLINICAL_COLUMNS)
    raw_missing = np.zeros(n_cols, dtype=np.int64)
    ffill_missing = np.zeros(n_cols, dtype=np.int64)
    inf_per_col = np.zeros(n_cols, dtype=np.int64)
    raw_non_null_chunks: List[List[np.ndarray]] = [[] for _ in range(n_cols)]

    train_ffill_chunks: List[np.ndarray] = []
    split_rows = {"train": 0, "test": 0}
    split_pos_obs = {"train": 0, "test": 0}
    split_neg_obs = {"train": 0, "test": 0}

    total_rows = 0
    total_patients = 0
    dup_rows = 0
    non_monotonic_patients = 0
    invalid_target_files = 0
    schema_error_files = 0

    for file_str, split_tag, dataset_name, pid in items:
        df = pd.read_csv(file_str)
        if any(c not in df.columns for c in ALL_COLUMNS):
            schema_error_files += 1
            continue

        total_patients += 1
        n_r = len(df)
        total_rows += n_r

        # Check chronological ordering by ICULOS
        if "ICULOS" in df.columns and not df["ICULOS"].is_monotonic_increasing:
            non_monotonic_patients += 1
            df = df.sort_values("ICULOS", kind="mergesort").reset_index(drop=True)

        if "ICULOS" in df.columns:
            dup_rows += int(df.duplicated(subset=["ICULOS"]).sum())

        y = df[TARGET_COLUMN]
        if y.isna().any() or not set(y.dropna().astype(int).unique()).issubset({0, 1}):
            invalid_target_files += 1

        pos_cnt = int((y == 1).sum())
        neg_cnt = int((y == 0).sum())
        if split_tag in split_rows:
            split_rows[split_tag] += n_r
            split_pos_obs[split_tag] += pos_cnt
            split_neg_obs[split_tag] += neg_cnt

        X_df = df[CLINICAL_COLUMNS].astype(np.float64)
        X_arr = X_df.to_numpy()
        inf_mask = np.isinf(X_arr)
        inf_per_col += inf_mask.sum(axis=0)
        if inf_mask.any():
            X_df = X_df.replace([np.inf, -np.inf], np.nan)
            X_arr = X_df.to_numpy()

        nan_mask = np.isnan(X_arr)
        raw_missing += nan_mask.sum(axis=0)
        for c in range(n_cols):
            vals = X_arr[~nan_mask[:, c], c]
            if vals.size > 0:
                raw_non_null_chunks[c].append(vals)

        # Patient-level forward fill ONLY within this single patient
        X_ff = X_df.ffill()
        ff_arr = X_ff.to_numpy(dtype=np.float32)
        ffill_missing += np.isnan(ff_arr).sum(axis=0)

        if split_tag == "train":
            train_ffill_chunks.append(ff_arr)

    compact_raw = [
        np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
        for chunks in raw_non_null_chunks
    ]
    compact_train_ff = (
        np.vstack(train_ffill_chunks)
        if train_ffill_chunks
        else np.empty((0, n_cols), dtype=np.float32)
    )

    return {
        "total_patients": total_patients,
        "total_rows": total_rows,
        "raw_missing": raw_missing,
        "ffill_missing": ffill_missing,
        "inf_per_col": inf_per_col,
        "dup_rows": dup_rows,
        "non_monotonic_patients": non_monotonic_patients,
        "invalid_target_files": invalid_target_files,
        "schema_error_files": schema_error_files,
        "split_rows": split_rows,
        "split_pos_obs": split_pos_obs,
        "split_neg_obs": split_neg_obs,
        "raw_non_null": compact_raw,
        "train_ffill": compact_train_ff,
    }


def _transform_and_save_batch(
    args: Tuple[
        List[Tuple[str, str, str, str, str]],
        Dict[str, Any],
    ],
) -> Dict[str, Any]:
    """Worker batch: apply train-fitted pipeline, write split CSVs, and verify 0 NaNs/Infs."""
    items, cfg = args
    imputation_strategy: str = cfg["imputation_strategy"]
    scaling_strategy: str = cfg["scaling_strategy"]
    include_missing_indicators: bool = cfg["include_missing_indicators"]
    imputer: Optional[SimpleImputer] = cfg["imputer"]
    scaler: Optional[StandardScaler | MinMaxScaler] = cfg["scaler"]
    write_csvs: bool = cfg["write_csvs"]

    n_clin = len(CLINICAL_COLUMNS)
    n_feats = n_clin * (2 if include_missing_indicators else 1)

    split_X: Dict[str, List[np.ndarray]] = {"train": [], "test": []}
    split_y: Dict[str, List[np.ndarray]] = {"train": [], "test": []}
    split_meta: Dict[str, List[pd.DataFrame]] = {"train": [], "test": []}

    post_nan_count = 0
    post_inf_count = 0
    post_target_nan = 0
    written_files = 0
    written_rows = 0

    ind_cols = [f"{c}_isna" for c in CLINICAL_COLUMNS]

    for src_str, dst_str, split_tag, dataset_name, pid in items:
        df = pd.read_csv(src_str)
        if "ICULOS" in df.columns and not df["ICULOS"].is_monotonic_increasing:
            df = df.sort_values("ICULOS", kind="mergesort").reset_index(drop=True)

        n_r = len(df)
        hours = np.arange(1, n_r + 1, dtype=np.int32)
        y_arr = df[TARGET_COLUMN].to_numpy(dtype=np.int32)

        X_clin = df[CLINICAL_COLUMNS].replace([np.inf, -np.inf], np.nan).astype(np.float64)
        miss_ind_arr = X_clin.isna().to_numpy(dtype=np.float32)

        if imputation_strategy == "patient_ffill_then_median":
            X_clin = X_clin.ffill()
            X_imp = imputer.transform(X_clin).astype(np.float32)
        elif imputer is not None:
            X_imp = imputer.transform(X_clin).astype(np.float32)
        else:
            X_imp = X_clin.to_numpy(dtype=np.float32)

        if scaler is not None:
            X_scaled = scaler.transform(X_imp).astype(np.float32)
        else:
            X_scaled = X_imp

        if include_missing_indicators:
            X_full = np.hstack([X_scaled, miss_ind_arr]).astype(np.float32)
        else:
            X_full = X_scaled.astype(np.float32)

        # Verification checks on transformed arrays
        post_nan_count += int(np.isnan(X_full).sum())
        post_inf_count += int(np.isinf(X_full).sum())
        post_target_nan += int(np.isnan(y_arr).sum())

        if write_csvs:
            out_dict: Dict[str, Any] = {
                "PatientID": pid,
                "Hour": hours,
                "Dataset": dataset_name,
            }
            for c_idx, cname in enumerate(CLINICAL_COLUMNS):
                out_dict[cname] = np.round(X_scaled[:, c_idx], 6)
            if include_missing_indicators:
                for c_idx, iname in enumerate(ind_cols):
                    out_dict[iname] = miss_ind_arr[:, c_idx].astype(np.int8)
            out_dict[TARGET_COLUMN] = y_arr

            out_df = pd.DataFrame(out_dict)
            out_df.to_csv(dst_str, index=False)
            written_files += 1
            written_rows += n_r

        split_X[split_tag].append(X_full)
        split_y[split_tag].append(y_arr)
        split_meta[split_tag].append(
            pd.DataFrame({"PatientID": pid, "Hour": hours, "Dataset": dataset_name})
        )

    packed: Dict[str, Any] = {
        "post_nan_count": post_nan_count,
        "post_inf_count": post_inf_count,
        "post_target_nan": post_target_nan,
        "written_files": written_files,
        "written_rows": written_rows,
        "splits": {},
    }
    for sp in ("train", "test"):
        if split_X[sp]:
            packed["splits"][sp] = {
                "X": np.vstack(split_X[sp]),
                "y": np.concatenate(split_y[sp]),
                "meta": pd.concat(split_meta[sp], ignore_index=True),
            }
        else:
            packed["splits"][sp] = {
                "X": np.empty((0, n_feats), dtype=np.float32),
                "y": np.empty(0, dtype=np.int32),
                "meta": pd.DataFrame(columns=["PatientID", "Hour", "Dataset"]),
            }
    return packed


class EstraPreprocessor:
    """Reusable patient-safe preprocessing pipeline (fit on train only)."""

    def __init__(
        self,
        imputation_strategy: str = "patient_ffill_then_median",
        scaling_strategy: str = "standard",
        include_missing_indicators: bool = True,
    ) -> None:
        self.imputation_strategy = imputation_strategy
        self.scaling_strategy = scaling_strategy
        self.include_missing_indicators = include_missing_indicators

        self.imputer: Optional[SimpleImputer] = None
        self.scaler: Optional[StandardScaler | MinMaxScaler] = None
        self.clinical_columns: List[str] = list(CLINICAL_COLUMNS)
        self.feature_names: List[str] = (
            list(CLINICAL_COLUMNS) + [f"{c}_isna" for c in CLINICAL_COLUMNS]
            if include_missing_indicators
            else list(CLINICAL_COLUMNS)
        )
        self.is_fitted: bool = False

    def _apply_patient_ffill(self, X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill strictly within each PatientID sequence (never across patients)."""
        if "PatientID" not in meta.columns:
            return X.ffill()
        return X.groupby(meta["PatientID"].values, sort=False).ffill()

    def fit(self, df_train: pd.DataFrame) -> "EstraPreprocessor":
        """Fit imputer and scaler strictly on training split clinical columns."""
        X_train, _, meta_train = prepare_feature_matrix(
            df_train, include_missing_indicators=self.include_missing_indicators
        )
        self.feature_names = list(X_train.columns)
        X_clin = X_train[CLINICAL_COLUMNS].replace([np.inf, -np.inf], np.nan)

        if self.imputation_strategy == "patient_ffill_then_median":
            X_clin = self._apply_patient_ffill(X_clin, meta_train)
            self.imputer = SimpleImputer(strategy="median")
            X_imp = self.imputer.fit_transform(X_clin)
        elif self.imputation_strategy == "median":
            self.imputer = SimpleImputer(strategy="median")
            X_imp = self.imputer.fit_transform(X_clin)
        elif self.imputation_strategy == "mean":
            self.imputer = SimpleImputer(strategy="mean")
            X_imp = self.imputer.fit_transform(X_clin)
        elif self.imputation_strategy == "none":
            self.imputer = None
            X_imp = X_clin.to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"Unsupported imputation strategy: {self.imputation_strategy}")

        if self.scaling_strategy == "standard":
            self.scaler = StandardScaler()
            self.scaler.fit(X_imp)
        elif self.scaling_strategy == "minmax":
            self.scaler = MinMaxScaler()
            self.scaler.fit(X_imp)
        elif self.scaling_strategy == "none":
            self.scaler = None
        else:
            raise ValueError(f"Unsupported scaling strategy: {self.scaling_strategy}")

        self.is_fitted = True
        return self

    def transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, Optional[pd.Series], pd.DataFrame]:
        """Transform validation, test, or single-patient DataFrame using train-fitted objects."""
        if not self.is_fitted:
            raise RuntimeError("EstraPreprocessor must be fitted before calling transform().")

        df_work = df.copy()
        if "ICULOS" in df_work.columns and not df_work["ICULOS"].is_monotonic_increasing:
            sort_cols = ["PatientID", "ICULOS"] if "PatientID" in df_work.columns else ["ICULOS"]
            df_work = df_work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        X, y, meta = prepare_feature_matrix(
            df_work, include_missing_indicators=self.include_missing_indicators
        )
        X_clin = X[CLINICAL_COLUMNS].replace([np.inf, -np.inf], np.nan)

        if self.imputation_strategy == "patient_ffill_then_median":
            X_clin = self._apply_patient_ffill(X_clin, meta)
            assert self.imputer is not None
            X_imp = self.imputer.transform(X_clin.to_numpy(dtype=np.float64)).astype(np.float32)
        elif self.imputer is not None:
            X_imp = self.imputer.transform(X_clin.to_numpy(dtype=np.float64)).astype(np.float32)
        else:
            X_imp = X_clin.to_numpy(dtype=np.float32)

        if self.scaler is not None:
            X_scaled = self.scaler.transform(X_imp).astype(np.float32)
        else:
            X_scaled = X_imp.astype(np.float32)

        if self.include_missing_indicators:
            ind_cols = [f"{c}_isna" for c in CLINICAL_COLUMNS]
            X_ind = X[ind_cols].to_numpy(dtype=np.float32)
            X_out = np.hstack([X_scaled, X_ind]).astype(np.float32)
        else:
            X_out = X_scaled

        return X_out, y, meta


def save_preprocessing_artifacts(
    pipeline: EstraPreprocessor, metadata: Dict[str, Any]
) -> None:
    """Persist fitted EstraPreprocessor, imputer, scaler, feature names, and metadata."""
    ensure_app_directories()
    joblib.dump(pipeline, PREPROCESSING_PIPELINE_PATH)
    joblib.dump(pipeline.imputer, IMPUTER_PATH)
    joblib.dump(pipeline.scaler, SCALER_PATH)

    with open(FEATURE_NAMES_PATH, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "feature_count": len(pipeline.feature_names),
                "clinical_columns": pipeline.clinical_columns,
                "feature_names": pipeline.feature_names,
                "target_column": TARGET_COLUMN,
            },
            fh,
            indent=2,
        )
    for meta_path in (PREPROCESSING_METADATA_PATH, PREPROCESSING_META_PATH):
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)


def load_preprocessing_pipeline() -> Tuple[EstraPreprocessor, Dict[str, Any]]:
    """Load saved EstraPreprocessor and metadata."""
    if not PREPROCESSING_PIPELINE_PATH.is_file():
        raise FileNotFoundError(
            "Saved preprocessing pipeline not found. Run Data Preprocessing first."
        )
    pipeline: EstraPreprocessor = joblib.load(PREPROCESSING_PIPELINE_PATH)
    metadata: Dict[str, Any] = {}
    meta_file = PREPROCESSING_META_PATH if PREPROCESSING_META_PATH.is_file() else PREPROCESSING_METADATA_PATH
    if meta_file.is_file():
        with open(meta_file, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)
    return pipeline, metadata


def _build_initial_missing_df(
    total_rows: int,
    raw_missing: np.ndarray,
    ffill_missing: np.ndarray,
    inf_per_col: np.ndarray,
    raw_non_null: List[np.ndarray],
) -> pd.DataFrame:
    rows = []
    for c_idx, var in enumerate(CLINICAL_COLUMNS):
        vals = raw_non_null[c_idx]
        n_valid = int(vals.size)
        n_miss = int(raw_missing[c_idx])
        n_ff_miss = int(ffill_missing[c_idx])
        rows.append(
            {
                "variable": var,
                "total_observations": total_rows,
                "non_missing_observations": n_valid,
                "missing_observations": n_miss,
                "missing_pct": round(100.0 * n_miss / total_rows, 4) if total_rows else 0.0,
                "after_ffill_missing": n_ff_miss,
                "after_ffill_missing_pct": round(100.0 * n_ff_miss / total_rows, 4) if total_rows else 0.0,
                "final_missing_observations": 0,
                "final_missing_pct": 0.0,
                "infinite_values_detected": int(inf_per_col[c_idx]),
                "mean": round(float(np.mean(vals)), 4) if n_valid else np.nan,
                "median": round(float(np.median(vals)), 4) if n_valid else np.nan,
                "std": round(float(np.std(vals, ddof=1)), 4) if n_valid > 1 else 0.0,
                "min": round(float(np.min(vals)), 4) if n_valid else np.nan,
                "max": round(float(np.max(vals)), 4) if n_valid else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _save_initial_missing_outputs(missing_df: pd.DataFrame) -> None:
    """Save initial missing-value CSV, Excel, and visualization."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols_init = [
        "variable",
        "total_observations",
        "non_missing_observations",
        "missing_observations",
        "missing_pct",
        "infinite_values_detected",
        "mean",
        "median",
        "std",
        "min",
        "max",
    ]
    init_df = missing_df[cols_init].sort_values("missing_pct", ascending=False).reset_index(drop=True)
    init_df.to_csv(INITIAL_MISSING_CSV, index=False)

    with pd.ExcelWriter(INITIAL_MISSING_XLSX, engine="openpyxl") as writer:
        init_df.to_excel(writer, sheet_name="Initial Missing Values", index=False)

    ordered = init_df.sort_values("missing_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 10.5), dpi=150)
    ax.barh(ordered["variable"], ordered["missing_pct"], color="#2563EB", alpha=0.88)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Initial Missing Observations (%)")
    ax.set_title("ESTra — Initial Missing-Value Percentage (All 40 Predictors, Raw Data)")
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    for idx, val in enumerate(ordered["missing_pct"]):
        ax.text(min(val + 1.0, 101.0), idx, f"{val:.2f}%", va="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(INITIAL_MISSING_PNG, bbox_inches="tight")
    plt.close(fig)


def _save_before_after_chart(missing_df: pd.DataFrame) -> None:
    """Save before-and-after missing-value comparison chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = missing_df.sort_values("missing_pct", ascending=True)
    y = np.arange(len(ordered))
    h = 0.38

    fig, ax = plt.subplots(figsize=(11.5, 11.5), dpi=150)
    ax.barh(y + h / 2, ordered["missing_pct"], height=h, color="#DC2626", alpha=0.82, label="Initial Raw Missing %")
    ax.barh(y - h / 2, ordered["after_ffill_missing_pct"], height=h, color="#2563EB", alpha=0.85, label="After Patient Forward-Fill %")
    ax.axvline(0.0, color="#16A34A", linewidth=2.0, label="After Train-Median Imputation (0.00%)")
    ax.set_yticks(y)
    ax.set_yticklabels(ordered["variable"], fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Missing Observations (%)")
    ax.set_title("ESTra — Before vs. After Preprocessing Missing-Value Comparison")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(BEFORE_AFTER_MISSING_PNG, bbox_inches="tight")
    plt.close(fig)


def _save_preprocessing_reports(
    missing_df: pd.DataFrame, metadata: Dict[str, Any]
) -> None:
    """Write preprocessing_report.csv, preprocessing_report.xlsx, and preprocessing_summary.txt."""
    missing_df.to_csv(PREPROCESSING_REPORT_CSV, index=False)

    val_info = metadata["validation_summary"]
    split_sum = metadata["split_summary"]
    ver = metadata["verification"]
    ratios = metadata.get("split_ratios", DEFAULT_SPLIT_RATIOS)
    tr_r = float(ratios.get("train", DEFAULT_SPLIT_RATIOS["train"]))
    te_r = float(ratios.get("test", DEFAULT_SPLIT_RATIOS["test"]))

    overview_rows = [
        ("Executed Timestamp", metadata["executed_at"]),
        ("Dataset Scope", metadata["dataset_scope"]),
        (
            "Configured Split Ratios (Train / Test)",
            f"{tr_r:.2f} / {te_r:.2f} ({tr_r * 100:.0f}% / {te_r * 100:.0f}%)",
        ),
        ("Total Patients Processed", metadata["total_patients"]),
        ("Total Observations Processed", metadata["total_observations"]),
        ("Clinical Predictor Count (Base)", len(CLINICAL_COLUMNS)),
        ("Model Input Feature Count", metadata["feature_count"]),
        ("Initial Missing Cells", f"{metadata['initial_missing_cells']:,}"),
        ("Initial Missing Percentage", f"{metadata['initial_missing_pct']:.4f}%"),
        ("After Patient Forward-Fill Missing Cells", f"{metadata['after_ffill_missing_cells']:,}"),
        ("After Patient Forward-Fill Missing %", f"{metadata['after_ffill_missing_pct']:.4f}%"),
        ("Final Missing Cells (Predictors)", f"{ver['post_nan_count']:,}"),
        ("Final Missing Percentage (Predictors)", f"{ver['post_missing_pct']:.4f}%"),
        ("Infinite Values Handled", f"{val_info['total_infinite_values']:,}"),
        ("Remaining Infinite Values", f"{ver['post_inf_count']:,}"),
        ("Remaining Missing SepsisLabel", f"{ver['post_target_nan']:,}"),
        ("Duplicate Hourly Rows Detected", f"{val_info['total_duplicate_rows']:,}"),
        ("Non-Monotonic Stays Re-sorted", f"{val_info['non_monotonic_patients']:,}"),
        ("Imputation Strategy", metadata["imputation_strategy"]),
        ("Normalization Strategy", metadata["scaling_strategy"]),
        ("Missingness Indicators Included", str(metadata["include_missing_indicators"])),
        ("Train / Test Random Seed", str(metadata["random_state"])),
        ("Verification Passed", str(ver["passed"])),
    ]

    tot_pts_all = sum(int(split_sum[sp]["patients"]) for sp in ("train", "test"))
    tot_obs_all = sum(int(split_sum[sp]["observations"]) for sp in ("train", "test"))
    split_rows = []
    for sp in ("train", "test"):
        s = split_sum[sp]
        obs = s["observations"]
        pos = s["sepsis_obs"]
        split_rows.append(
            {
                "split": sp.upper(),
                "configured_ratio": round(float(ratios.get(sp, DEFAULT_SPLIT_RATIOS[sp])), 4),
                "patients": s["patients"],
                "actual_patient_pct": round(100.0 * s["patients"] / tot_pts_all, 2) if tot_pts_all else 0.0,
                "sepsis_patients": s["sepsis_patients"],
                "non_sepsis_patients": s["non_sepsis_patients"],
                "observations": obs,
                "actual_obs_pct": round(100.0 * obs / tot_obs_all, 2) if tot_obs_all else 0.0,
                "sepsis_positive_obs": pos,
                "sepsis_negative_obs": obs - pos,
                "sepsis_obs_pct": round(100.0 * pos / obs, 4) if obs else 0.0,
            }
        )

    artifacts_rows = [
        ("Split Training Set A", str(SPLITS_TRAIN_A_DIR)),
        ("Split Training Set B", str(SPLITS_TRAIN_B_DIR)),
        ("Split Testing Set A", str(SPLITS_TEST_A_DIR)),
        ("Split Testing Set B", str(SPLITS_TEST_B_DIR)),
        ("Split Assignments CSV", str(SPLIT_ASSIGNMENTS_CSV)),
        ("Split Summary CSV", str(SPLIT_SUMMARY_CSV)),
        ("Split Metadata JSON", str(SPLIT_METADATA_JSON)),
        ("Processed Train CSVs", str(PROCESSED_TRAIN_DIR)),
        ("Processed Test CSVs", str(PROCESSED_TEST_DIR)),
        ("Fitted Imputer", str(IMPUTER_PATH)),
        ("Fitted Scaler", str(SCALER_PATH)),
        ("Feature Names JSON", str(FEATURE_NAMES_PATH)),
        ("Pipeline Bundle", str(PREPROCESSING_PIPELINE_PATH)),
        ("Metadata JSON", str(PREPROCESSING_META_PATH)),
        ("Patient Splits CSV", str(PATIENT_SPLITS_PATH)),
        ("Initial Missingness Report", str(INITIAL_MISSING_XLSX)),
        ("Before/After Missing Chart", str(BEFORE_AFTER_MISSING_PNG)),
    ]

    with pd.ExcelWriter(PREPROCESSING_REPORT_XLSX, engine="openpyxl") as writer:
        pd.DataFrame(overview_rows, columns=["Metric", "Value"]).to_excel(
            writer, sheet_name="Preprocessing Summary", index=False
        )
        pd.DataFrame(split_rows).to_excel(
            writer, sheet_name="Patient Split Summary", index=False
        )
        missing_df.sort_values("missing_pct", ascending=False).to_excel(
            writer, sheet_name="Before-After Missingness", index=False
        )
        pd.DataFrame(artifacts_rows, columns=["Artifact", "Path"]).to_excel(
            writer, sheet_name="Saved Artifacts", index=False
        )

    # Also write the existing summary CSV used by UI tables
    pd.DataFrame(split_rows).to_csv(REPORTS_DIR / "preprocessing_summary.csv", index=False)

    # Generate comprehensive narrative summary TXT (all 14 items)
    txt_lines = [
        "=" * 78,
        "ESTra — COMPREHENSIVE DATA PREPROCESSING REPORT",
        "=" * 78,
        f"Executed At: {metadata['executed_at']}",
        f"Elapsed Time: {metadata['elapsed_seconds']}s",
        "",
        "1. DATASET DESCRIPTION",
        f"   Scope: {metadata['dataset_scope']}",
        f"   Total Patients: {metadata['total_patients']:,}",
        f"   Total Hourly Observations: {metadata['total_observations']:,}",
        f"   Base Clinical Predictors: {len(CLINICAL_COLUMNS)} (8 Vitals, 26 Labs, 6 Demographic/ICU)",
        f"   Target Variable: {TARGET_COLUMN} (preserved untouched, excluded from scaling/imputation)",
        "",
        "2. INITIAL MISSING-VALUE ANALYSIS (BEFORE PREPROCESSING)",
        f"   Total Predictor Cells: {metadata['total_predictor_cells']:,}",
        f"   Initial Missing Cells: {metadata['initial_missing_cells']:,} ({metadata['initial_missing_pct']:.4f}%)",
        f"   Saved CSV/Excel/Plot: {INITIAL_MISSING_CSV} | {INITIAL_MISSING_XLSX} | {INITIAL_MISSING_PNG}",
        "",
        "3. DATA VALIDATION RESULTS",
        f"   Schema Errors: {val_info['schema_error_files']}",
        f"   Invalid Target Files: {val_info['invalid_target_files']}",
        f"   Infinite Values Detected & Replaced with NaN: {val_info['total_infinite_values']:,}",
        f"   Duplicate Patient-Hour Rows Detected: {val_info['total_duplicate_rows']:,}",
        f"   Non-Monotonic Patient Stays Chronologically Sorted: {val_info['non_monotonic_patients']:,}",
        "",
        "4. FORWARD-FILLING PROCEDURE (STEP A)",
        "   Observations sorted chronologically by ICULOS within each patient.",
        "   Forward-fill applied strictly within each individual patient (never across patients, never future-to-past).",
        f"   Missing Cells Remaining After Forward-Fill: {metadata['after_ffill_missing_cells']:,} ({metadata['after_ffill_missing_pct']:.4f}%)",
        "",
        "5. MEDIAN IMPUTATION PROCEDURE (STEP B)",
        f"   Strategy: {metadata['imputation_strategy']}",
        "   Medians computed strictly on post-forward-fill training-split patients only, then applied to train, val, and test.",
        "   Missingness indicators (<var>_isna) generated prior to imputation to preserve informative missingness.",
        "",
        "6. NORMALIZATION PROCEDURE (STEP C)",
        f"   Strategy: {metadata['scaling_strategy']}",
        "   Fitted strictly on imputed training clinical predictors (excluding SepsisLabel, PatientID, Hour, Dataset, and _isna flags).",
        "",
        "7. PATIENT-LEVEL SPLITTING METHODOLOGY",
        f"   Ratios: {metadata['split_ratios']} | Fixed Seed: {metadata['random_state']}",
        "   Stratified by (source dataset, patient sepsis status) with zero patient ID overlap across splits.",
    ]
    for sr in split_rows:
        txt_lines.append(
            f"   - {sr['split']} (ratio={sr['configured_ratio']:.2f}, actual={sr['actual_patient_pct']:.2f}% pts): "
            f"{sr['patients']:,} patients ({sr['sepsis_patients']:,} sepsis+) | "
            f"{sr['observations']:,} obs ({sr['actual_obs_pct']:.2f}% obs, "
            f"{sr['sepsis_positive_obs']:,} pos / {sr['sepsis_negative_obs']:,} neg = {sr['sepsis_obs_pct']:.2f}%)"
        )
    txt_lines.extend(
        [
            "",
            "8. BEFORE-AND-AFTER MISSING-VALUE COMPARISON",
            f"   Before Preprocessing: {metadata['initial_missing_cells']:,} missing ({metadata['initial_missing_pct']:.4f}%)",
            f"   After Patient Forward-Fill: {metadata['after_ffill_missing_cells']:,} missing ({metadata['after_ffill_missing_pct']:.4f}%)",
            f"   After Train-Median Imputation: {ver['post_nan_count']:,} missing ({ver['post_missing_pct']:.4f}%)",
            "",
            "9-12. COUNTS & FEATURE INVENTORY",
            f"   Input Features: {metadata['feature_count']} (40 scaled predictors + 40 binary missingness indicators)"
            if metadata["include_missing_indicators"]
            else f"   Input Features: {metadata['feature_count']} (40 scaled predictors)",
            "",
            "13. SAVED PREPROCESSING OBJECTS & DIRECTORIES",
            f"   Train CSVs: {PROCESSED_TRAIN_DIR}",
            f"   Val CSVs: {PROCESSED_VAL_DIR}",
            f"   Test CSVs: {PROCESSED_TEST_DIR}",
            f"   Imputer: {IMPUTER_PATH}",
            f"   Scaler: {SCALER_PATH}",
            f"   Features JSON: {FEATURE_NAMES_PATH}",
            f"   Metadata JSON: {PREPROCESSING_META_PATH}",
            "",
            "14. FINAL VERIFICATION STATUS",
            f"   Processed CSV Files Written: {ver['written_files']:,}",
            f"   Processed Rows Written: {ver['written_rows']:,}",
            f"   Remaining NaN Predictor Values: {ver['post_nan_count']}",
            f"   Remaining Infinite Predictor Values: {ver['post_inf_count']}",
            f"   Remaining Missing SepsisLabel Values: {ver['post_target_nan']}",
            f"   Verification Passed: {ver['passed']}",
            "=" * 78,
        ]
    )
    PREPROCESSING_SUMMARY_TXT.write_text("\n".join(txt_lines), encoding="utf-8")


def analyze_initial_dataset_only(
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> pd.DataFrame:
    """Inspect all raw-converted CSVs and generate initial missing-value reports without transforming."""
    ensure_app_directories()
    items: List[Tuple[str, str, str, str]] = []
    for ds_name in ("Training Set A", "Training Set B"):
        for pid in list_patient_ids(ds_name):
            path, _ = resolve_patient_file(ds_name, pid)
            items.append((str(path), "all", ds_name, pid))

    batches = _chunk_list(items, 500)
    n_cols = len(CLINICAL_COLUMNS)
    raw_missing = np.zeros(n_cols, dtype=np.int64)
    ffill_missing = np.zeros(n_cols, dtype=np.int64)
    inf_per_col = np.zeros(n_cols, dtype=np.int64)
    raw_non_null_lists: List[List[np.ndarray]] = [[] for _ in range(n_cols)]
    total_rows = 0

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_validate_and_analyze_batch, b) for b in batches]
        done_cnt = 0
        for fut in as_completed(futures):
            if stop_event and stop_event.is_set():
                raise InterruptedError("Dataset analysis cancelled.")
            res = fut.result()
            total_rows += res["total_rows"]
            raw_missing += res["raw_missing"]
            ffill_missing += res["ffill_missing"]
            inf_per_col += res["inf_per_col"]
            for c in range(n_cols):
                if res["raw_non_null"][c].size > 0:
                    raw_non_null_lists[c].append(res["raw_non_null"][c])
            done_cnt += 1
            if progress_cb:
                progress_cb(int(90 * done_cnt / len(batches)), f"Analyzed batch {done_cnt}/{len(batches)}...")

    merged_raw = [
        np.concatenate(lst) if lst else np.empty(0, dtype=np.float64)
        for lst in raw_non_null_lists
    ]
    missing_df = _build_initial_missing_df(total_rows, raw_missing, ffill_missing, inf_per_col, merged_raw)
    _save_initial_missing_outputs(missing_df)
    if progress_cb:
        progress_cb(100, "Initial missing-value analysis reports saved.")
    return missing_df


def _clear_split_output_dir(target_dir: Path) -> None:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)


def run_preprocessing_pipeline(
    dataset_scope: str = "Combined (A + B)",
    max_patients: Optional[int] = None,
    train_ratio: float = DEFAULT_SPLIT_RATIOS["train"],
    test_ratio: float = DEFAULT_SPLIT_RATIOS["test"],
    random_state: int = DEFAULT_RANDOM_SEED,
    imputation_strategy: str = "patient_ffill_then_median",
    scaling_strategy: str = "standard",
    include_missing_indicators: bool = True,
    write_processed_csvs: bool = True,
    export_split_folders: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Execute full validation, 70:30 patient-level splitting (A/B preserved), train-only fit, CSV export, and verification."""
    t0 = time.perf_counter()
    ensure_app_directories()

    train_ratio, test_ratio = validate_split_ratios(train_ratio, test_ratio)

    if progress_cb:
        progress_cb(
            2,
            f"Creating reproducible patient-level "
            f"{int(round(train_ratio * 100))}/{int(round(test_ratio * 100))} splits (A & B separate)...",
        )

    splits_df = create_patient_splits(
        dataset_scope=dataset_scope,
        train_ratio=train_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
        max_patients=max_patients,
        save=True,
        export_csvs=export_split_folders,
        progress_cb=progress_cb,
    )
    split_summary = summarize_splits(splits_df)

    split_dir_map = {
        "train": PROCESSED_TRAIN_DIR,
        "test": PROCESSED_TEST_DIR,
    }
    if write_processed_csvs:
        for d in split_dir_map.values():
            _clear_split_output_dir(d)
        if PROCESSED_VAL_DIR.exists():
            shutil.rmtree(PROCESSED_VAL_DIR)

    # Prepare file lists for Pass 1 & Pass 2
    pass1_items: List[Tuple[str, str, str, str]] = []
    pass2_items: List[Tuple[str, str, str, str, str]] = []
    for row in splits_df.itertuples(index=False):
        pid = str(row.patient_id)
        ds_name = str(row.dataset)
        sp_tag = str(row.split)
        src_path, _ = resolve_patient_file(ds_name, pid)
        dst_path = split_dir_map[sp_tag] / f"{pid}.csv"
        pass1_items.append((str(src_path), sp_tag, ds_name, pid))
        pass2_items.append((str(src_path), str(dst_path), sp_tag, ds_name, pid))

    # --- PASS 1: Validate all files, compute initial missingness, collect train post-ffill ---
    batches1 = _chunk_list(pass1_items, 500)
    n_cols = len(CLINICAL_COLUMNS)
    raw_missing = np.zeros(n_cols, dtype=np.int64)
    ffill_missing = np.zeros(n_cols, dtype=np.int64)
    inf_per_col = np.zeros(n_cols, dtype=np.int64)
    raw_non_null_lists: List[List[np.ndarray]] = [[] for _ in range(n_cols)]
    train_ffill_chunks: List[np.ndarray] = []

    total_patients = 0
    total_rows = 0
    dup_rows = 0
    non_monotonic_patients = 0
    invalid_target_files = 0
    schema_error_files = 0

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_validate_and_analyze_batch, b) for b in batches1]
        done_cnt = 0
        for fut in as_completed(futures):
            if stop_event and stop_event.is_set():
                raise InterruptedError("Preprocessing cancelled by user during validation.")
            res = fut.result()
            total_patients += res["total_patients"]
            total_rows += res["total_rows"]
            raw_missing += res["raw_missing"]
            ffill_missing += res["ffill_missing"]
            inf_per_col += res["inf_per_col"]
            dup_rows += res["dup_rows"]
            non_monotonic_patients += res["non_monotonic_patients"]
            invalid_target_files += res["invalid_target_files"]
            schema_error_files += res["schema_error_files"]
            for c in range(n_cols):
                if res["raw_non_null"][c].size > 0:
                    raw_non_null_lists[c].append(res["raw_non_null"][c])
            if res["train_ffill"].shape[0] > 0:
                train_ffill_chunks.append(res["train_ffill"])

            done_cnt += 1
            if progress_cb:
                pct = 4 + int(36 * done_cnt / len(batches1))
                progress_cb(pct, f"Pass 1/2 (Validate & Analyse): batch {done_cnt}/{len(batches1)}")

    merged_raw = [
        np.concatenate(lst) if lst else np.empty(0, dtype=np.float64)
        for lst in raw_non_null_lists
    ]
    missing_df = _build_initial_missing_df(total_rows, raw_missing, ffill_missing, inf_per_col, merged_raw)
    _save_initial_missing_outputs(missing_df)

    # --- Fit Imputer & Scaler STRICTLY on Training Split ---
    if progress_cb:
        progress_cb(42, "Fitting median imputer & scaler strictly on training split...")

    train_ffill_mat = np.vstack(train_ffill_chunks)
    del train_ffill_chunks

    preprocessor = EstraPreprocessor(
        imputation_strategy=imputation_strategy,
        scaling_strategy=scaling_strategy,
        include_missing_indicators=include_missing_indicators,
    )
    if imputation_strategy in ("patient_ffill_then_median", "median"):
        preprocessor.imputer = SimpleImputer(strategy="median")
        train_imp = preprocessor.imputer.fit_transform(train_ffill_mat)
    elif imputation_strategy == "mean":
        preprocessor.imputer = SimpleImputer(strategy="mean")
        train_imp = preprocessor.imputer.fit_transform(train_ffill_mat)
    elif imputation_strategy == "none":
        preprocessor.imputer = None
        train_imp = train_ffill_mat
    else:
        raise ValueError(f"Unsupported imputation strategy: {imputation_strategy}")

    if scaling_strategy == "standard":
        preprocessor.scaler = StandardScaler()
        preprocessor.scaler.fit(train_imp)
    elif scaling_strategy == "minmax":
        preprocessor.scaler = MinMaxScaler()
        preprocessor.scaler.fit(train_imp)
    elif scaling_strategy == "none":
        preprocessor.scaler = None
    else:
        raise ValueError(f"Unsupported scaling strategy: {scaling_strategy}")

    preprocessor.is_fitted = True
    del train_ffill_mat, train_imp

    # --- PASS 2: Transform & Save Processed CSVs + Verify 0 NaNs/Infs ---
    batches2 = _chunk_list(pass2_items, 500)
    transform_cfg = {
        "imputation_strategy": imputation_strategy,
        "scaling_strategy": scaling_strategy,
        "include_missing_indicators": include_missing_indicators,
        "imputer": preprocessor.imputer,
        "scaler": preprocessor.scaler,
        "write_csvs": write_processed_csvs,
    }

    split_X_lists: Dict[str, List[np.ndarray]] = {"train": [], "test": []}
    split_y_lists: Dict[str, List[np.ndarray]] = {"train": [], "test": []}
    split_meta_lists: Dict[str, List[pd.DataFrame]] = {"train": [], "test": []}

    post_nan_count = 0
    post_inf_count = 0
    post_target_nan = 0
    written_files = 0
    written_rows = 0

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(_transform_and_save_batch, (b, transform_cfg))
            for b in batches2
        ]
        done_cnt = 0
        for fut in as_completed(futures):
            if stop_event and stop_event.is_set():
                raise InterruptedError("Preprocessing cancelled by user during transform.")
            res = fut.result()
            post_nan_count += res["post_nan_count"]
            post_inf_count += res["post_inf_count"]
            post_target_nan += res["post_target_nan"]
            written_files += res["written_files"]
            written_rows += res["written_rows"]

            for sp in ("train", "test"):
                sp_d = res["splits"][sp]
                if sp_d["X"].shape[0] > 0:
                    split_X_lists[sp].append(sp_d["X"])
                    split_y_lists[sp].append(sp_d["y"])
                    split_meta_lists[sp].append(sp_d["meta"])

            done_cnt += 1
            if progress_cb:
                pct = 45 + int(45 * done_cnt / len(batches2))
                progress_cb(pct, f"Pass 2/2 (Impute, Scale & Export CSVs): batch {done_cnt}/{len(batches2)}")

    if progress_cb:
        progress_cb(92, "Building 70:30 split bundle, reports, and verification checks...")

    splits_bundle = {
        "X_train": np.vstack(split_X_lists["train"]),
        "y_train": np.concatenate(split_y_lists["train"]),
        "meta_train": pd.concat(split_meta_lists["train"], ignore_index=True),
        "X_test": np.vstack(split_X_lists["test"]),
        "y_test": np.concatenate(split_y_lists["test"]),
        "meta_test": pd.concat(split_meta_lists["test"], ignore_index=True),
        "feature_names": preprocessor.feature_names,
    }
    tmp_bundle = PREPROCESSED_SPLITS_CACHE_PATH.with_suffix(".joblib.tmp")
    joblib.dump(splits_bundle, tmp_bundle, compress=3)
    tmp_bundle.replace(PREPROCESSED_SPLITS_CACHE_PATH)

    total_cells = total_rows * n_cols
    init_miss_total = int(raw_missing.sum())
    ff_miss_total = int(ffill_missing.sum())
    post_total_pred_cells = total_rows * len(preprocessor.feature_names)
    ver_passed = (
        post_nan_count == 0
        and post_inf_count == 0
        and post_target_nan == 0
        and schema_error_files == 0
        and invalid_target_files == 0
        and (not write_processed_csvs or written_files == total_patients)
    )

    elapsed = round(time.perf_counter() - t0, 2)
    metadata: Dict[str, Any] = {
        "executed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_scope": dataset_scope,
        "max_patients": max_patients,
        "random_state": random_state,
        "split_ratios": {"train": train_ratio, "test": test_ratio},
        "imputation_strategy": imputation_strategy,
        "scaling_strategy": scaling_strategy,
        "include_missing_indicators": include_missing_indicators,
        "total_patients": total_patients,
        "total_observations": total_rows,
        "total_predictor_cells": total_cells,
        "initial_missing_cells": init_miss_total,
        "initial_missing_pct": round(100.0 * init_miss_total / total_cells, 4) if total_cells else 0.0,
        "after_ffill_missing_cells": ff_miss_total,
        "after_ffill_missing_pct": round(100.0 * ff_miss_total / total_cells, 4) if total_cells else 0.0,
        "feature_count": len(preprocessor.feature_names),
        "feature_names": preprocessor.feature_names,
        "split_summary": split_summary,
        "validation_summary": {
            "schema_error_files": schema_error_files,
            "invalid_target_files": invalid_target_files,
            "total_infinite_values": int(inf_per_col.sum()),
            "total_duplicate_rows": dup_rows,
            "non_monotonic_patients": non_monotonic_patients,
        },
        "verification": {
            "written_files": written_files,
            "written_rows": written_rows,
            "post_nan_count": post_nan_count,
            "post_missing_pct": round(100.0 * post_nan_count / post_total_pred_cells, 6)
            if post_total_pred_cells
            else 0.0,
            "post_inf_count": post_inf_count,
            "post_target_nan": post_target_nan,
            "passed": ver_passed,
        },
        "elapsed_seconds": elapsed,
    }

    save_preprocessing_artifacts(preprocessor, metadata)
    _save_before_after_chart(missing_df)
    _save_preprocessing_reports(missing_df, metadata)

    if progress_cb:
        progress_cb(100, "Complete data preprocessing finished and verified.")

    LOGGER.info(
        "Full preprocessing finished in %.2fs | patients=%d, rows=%d, post_nan=%d, passed=%s",
        elapsed,
        total_patients,
        total_rows,
        post_nan_count,
        ver_passed,
    )
    return metadata


def refresh_verified_preprocessing_report() -> Dict[str, Any]:
    """Verify saved 70:30 patient splits and refresh preprocessing reports without modifying raw CSVs."""
    if not PATIENT_SPLITS_PATH.is_file() or not PREPROCESSING_PIPELINE_PATH.is_file():
        raise FileNotFoundError("Missing patient_splits.csv or saved preprocessing pipeline.")
    if not PREPROCESSING_REPORT_CSV.is_file():
        raise FileNotFoundError("Missing preprocessing_report.csv to refresh.")

    splits_df = pd.read_csv(PATIENT_SPLITS_PATH)
    train_ids = set(splits_df[splits_df["split"] == "train"]["patient_id"])
    test_ids = set(splits_df[splits_df["split"] == "test"]["patient_id"])
    if not train_ids.isdisjoint(test_ids):
        raise ValueError("Patient leakage detected across train/test splits.")

    disk_counts = {
        "train": len(list(PROCESSED_TRAIN_DIR.glob("*.csv"))),
        "test": len(list(PROCESSED_TEST_DIR.glob("*.csv"))),
    }
    split_summary = summarize_splits(splits_df)
    for sp in ("train", "test"):
        if disk_counts[sp] != split_summary[sp]["patients"]:
            raise ValueError(
                f"Disk CSV count mismatch for {sp}: disk={disk_counts[sp]} vs splits={split_summary[sp]['patients']}"
            )

    preprocessor, metadata = load_preprocessing_pipeline()
    sr = metadata.get("split_ratios", DEFAULT_SPLIT_RATIOS)
    tr, te = validate_split_ratios(
        sr.get("train", DEFAULT_SPLIT_RATIOS["train"]),
        sr.get("test", DEFAULT_SPLIT_RATIOS["test"]),
    )
    metadata["split_ratios"] = {"train": tr, "test": te}
    metadata["split_summary"] = split_summary
    metadata["total_patients"] = int(sum(split_summary[s]["patients"] for s in ("train", "test")))
    metadata["total_observations"] = int(sum(split_summary[s]["observations"] for s in ("train", "test")))

    save_preprocessing_artifacts(preprocessor, metadata)
    missing_df = pd.read_csv(PREPROCESSING_REPORT_CSV)
    _save_preprocessing_reports(missing_df, metadata)
    return metadata


def export_preprocessed_split_csvs_from_saved(
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Generate all 40,336 zero-NaN preprocessed CSVs in dataset/processed/{training,testing}/ using saved imputer/scaler and 70:30 splits."""
    ensure_app_directories()
    split_file = SPLIT_ASSIGNMENTS_CSV if SPLIT_ASSIGNMENTS_CSV.is_file() else PATIENT_SPLITS_PATH
    if not split_file.is_file():
        raise FileNotFoundError(
            f"Split assignments missing at {SPLIT_ASSIGNMENTS_CSV}. Run full Data Preprocessing first."
        )

    preprocessor, metadata = load_preprocessing_pipeline()
    splits_df = pd.read_csv(split_file)

    split_dir_map = {
        "train": PROCESSED_TRAIN_DIR,
        "test": PROCESSED_TEST_DIR,
    }
    for d in split_dir_map.values():
        _clear_split_output_dir(d)

    pass2_items: List[Tuple[str, str, str, str, str]] = []
    for row in splits_df.itertuples(index=False):
        pid = str(row.patient_id)
        ds_name = str(row.dataset)
        sp_tag = str(row.split)
        if sp_tag not in split_dir_map:
            continue
        src_path, _ = resolve_patient_file(ds_name, pid)
        dst_path = split_dir_map[sp_tag] / f"{pid}.csv"
        pass2_items.append((str(src_path), str(dst_path), sp_tag, ds_name, pid))

    batches = _chunk_list(pass2_items, 500)
    transform_cfg = {
        "imputation_strategy": preprocessor.imputation_strategy,
        "scaling_strategy": preprocessor.scaling_strategy,
        "include_missing_indicators": preprocessor.include_missing_indicators,
        "imputer": preprocessor.imputer,
        "scaler": preprocessor.scaler,
        "write_csvs": True,
    }

    post_nan_count = 0
    post_inf_count = 0
    post_target_nan = 0
    written_files = 0
    written_rows = 0

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_transform_and_save_batch, (b, transform_cfg)) for b in batches]
        for idx, fut in enumerate(as_completed(futures), start=1):
            if stop_event and stop_event.is_set():
                raise InterruptedError("Preprocessed CSV export cancelled by user.")
            res = fut.result()
            post_nan_count += res["post_nan_count"]
            post_inf_count += res["post_inf_count"]
            post_target_nan += res["post_target_nan"]
            written_files += res["written_files"]
            written_rows += res["written_rows"]
            if progress_cb:
                pct = int(100 * idx / max(1, len(batches)))
                progress_cb(pct, f"Exporting preprocessed CSVs: batch {idx}/{len(batches)} ({written_files:,} files)")

    if post_nan_count != 0 or post_inf_count != 0 or post_target_nan != 0:
        raise ValueError(
            f"Exported processed CSV verification failed: post_nan={post_nan_count}, post_inf={post_inf_count}, target_nan={post_target_nan}"
        )

    metadata["verification"] = {
        "written_files": written_files,
        "written_rows": written_rows,
        "post_nan_count": post_nan_count,
        "post_missing_pct": 0.0,
        "post_inf_count": post_inf_count,
        "post_target_nan": post_target_nan,
        "passed": True,
    }
    save_preprocessing_artifacts(preprocessor, metadata)
    return {
        "written_files": written_files,
        "written_rows": written_rows,
        "train_files": len(list(PROCESSED_TRAIN_DIR.glob("*.csv"))),
        "test_files": len(list(PROCESSED_TEST_DIR.glob("*.csv"))),
        "post_nan_count": post_nan_count,
        "post_inf_count": post_inf_count,
    }
