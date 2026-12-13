"""Reproducible validation, patient-safe imputation, scaling, and artifact saving."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from backend.data_loader import load_patients_batch
from backend.data_split import create_patient_splits, summarize_splits
from backend.feature_engineering import prepare_feature_matrix
from backend.utils import get_logger
from config import (
    ALL_COLUMNS,
    CLINICAL_COLUMNS,
    DEFAULT_RANDOM_SEED,
    PREPROCESSED_SPLITS_CACHE_PATH,
    PREPROCESSING_METADATA_PATH,
    PREPROCESSING_PIPELINE_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
    ensure_app_directories,
)

LOGGER = get_logger("ESTra.Preprocessing")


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
        invalid_patient_ids = int(df["PatientID"].isna().sum() + (df["PatientID"].astype(str).str.strip() == "").sum())
        if "Hour" in df.columns:
            dup_count = int(df.duplicated(subset=["PatientID", "Hour"]).sum())

    y_vals = df[TARGET_COLUMN].dropna().unique()
    valid_target = set(int(v) for v in y_vals).issubset({0, 1}) and int(df[TARGET_COLUMN].isna().sum()) == 0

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


class EstraPreprocessor:
    """Reusable patient-safe preprocessing pipeline (fit on train only)."""

    def __init__(
        self,
        imputation_strategy: str = "patient_ffill_then_median",
        scaling_strategy: str = "none",
        include_missing_indicators: bool = True,
    ) -> None:
        self.imputation_strategy = imputation_strategy
        self.scaling_strategy = scaling_strategy
        self.include_missing_indicators = include_missing_indicators

        self.imputer: Optional[SimpleImputer] = None
        self.scaler: Optional[StandardScaler | MinMaxScaler] = None
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def _apply_patient_ffill(self, X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill strictly within each PatientID sequence (never across patients)."""
        if "PatientID" not in meta.columns:
            return X.ffill()
        X_base = X[CLINICAL_COLUMNS].copy()
        filled = X_base.groupby(meta["PatientID"].values, sort=False).ffill()
        X_out = X.copy()
        X_out[CLINICAL_COLUMNS] = filled
        return X_out

    def fit(self, df_train: pd.DataFrame) -> "EstraPreprocessor":
        """Fit imputer and scaler strictly on training split observations."""
        X_train, _, meta_train = prepare_feature_matrix(
            df_train, include_missing_indicators=self.include_missing_indicators
        )
        self.feature_names = list(X_train.columns)

        # Clean infinities if any exist
        X_work = X_train.replace([np.inf, -np.inf], np.nan)

        if self.imputation_strategy == "patient_ffill_then_median":
            X_work = self._apply_patient_ffill(X_work, meta_train)
            self.imputer = SimpleImputer(strategy="median")
            X_work_arr = self.imputer.fit_transform(X_work)
        elif self.imputation_strategy == "median":
            self.imputer = SimpleImputer(strategy="median")
            X_work_arr = self.imputer.fit_transform(X_work)
        elif self.imputation_strategy == "mean":
            self.imputer = SimpleImputer(strategy="mean")
            X_work_arr = self.imputer.fit_transform(X_work)
        elif self.imputation_strategy == "none":
            self.imputer = None
            X_work_arr = X_work.to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"Unsupported imputation strategy: {self.imputation_strategy}")

        if self.scaling_strategy == "standard":
            if self.imputation_strategy == "none":
                # StandardScaler preserves NaNs cleanly in modern scikit-learn
                self.scaler = StandardScaler()
            else:
                self.scaler = StandardScaler()
            self.scaler.fit(X_work_arr)
        elif self.scaling_strategy == "minmax":
            self.scaler = MinMaxScaler()
            self.scaler.fit(X_work_arr)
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

        X, y, meta = prepare_feature_matrix(
            df, include_missing_indicators=self.include_missing_indicators
        )
        X = X[self.feature_names].replace([np.inf, -np.inf], np.nan)

        if self.imputation_strategy == "patient_ffill_then_median":
            X = self._apply_patient_ffill(X, meta)
            assert self.imputer is not None
            X_arr = self.imputer.transform(X).astype(np.float32)
        elif self.imputer is not None:
            X_arr = self.imputer.transform(X).astype(np.float32)
        else:
            X_arr = X.to_numpy(dtype=np.float32)

        if self.scaler is not None:
            X_arr = self.scaler.transform(X_arr).astype(np.float32)

        return X_arr, y, meta


def save_preprocessing_pipeline(
    pipeline: EstraPreprocessor, metadata: Dict[str, Any]
) -> None:
    """Persist fitted EstraPreprocessor and JSON metadata."""
    ensure_app_directories()
    joblib.dump(pipeline, PREPROCESSING_PIPELINE_PATH)
    with open(PREPROCESSING_METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)


def load_preprocessing_pipeline() -> Tuple[EstraPreprocessor, Dict[str, Any]]:
    """Load saved EstraPreprocessor and metadata."""
    if not PREPROCESSING_PIPELINE_PATH.is_file():
        raise FileNotFoundError(
            "Saved preprocessing pipeline not found. Run Data Preprocessing first."
        )
    pipeline: EstraPreprocessor = joblib.load(PREPROCESSING_PIPELINE_PATH)
    metadata: Dict[str, Any] = {}
    if PREPROCESSING_METADATA_PATH.is_file():
        with open(PREPROCESSING_METADATA_PATH, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)
    return pipeline, metadata


def run_preprocessing_pipeline(
    dataset_scope: str = "Combined (A + B)",
    max_patients: Optional[int] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = DEFAULT_RANDOM_SEED,
    imputation_strategy: str = "patient_ffill_then_median",
    scaling_strategy: str = "none",
    include_missing_indicators: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Execute end-to-end validation, patient-level splitting, train-only fit, and artifact saving."""
    t0 = time.perf_counter()
    ensure_app_directories()

    if progress_cb:
        progress_cb(5, "Creating reproducible patient-level splits...")

    splits_df = create_patient_splits(
        dataset_scope=dataset_scope,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
        max_patients=max_patients,
        save=True,
    )
    split_summary = summarize_splits(splits_df)

    def _load_split_df(split_name: str, pct_start: int, pct_end: int) -> pd.DataFrame:
        sub = splits_df[splits_df["split"] == split_name]
        pairs = list(zip(sub["dataset"], sub["patient_id"]))

        def _sub_cb(sub_pct: int, msg: str) -> None:
            if progress_cb:
                scaled = pct_start + int((pct_end - pct_start) * (sub_pct / 100.0))
                progress_cb(scaled, f"[{split_name.upper()}] {msg}")

        return load_patients_batch(pairs, progress_cb=_sub_cb, stop_event=stop_event)

    df_train = _load_split_df("train", 10, 50)
    df_val = _load_split_df("val", 50, 65)
    df_test = _load_split_df("test", 65, 80)

    if progress_cb:
        progress_cb(82, "Validating observations & checking target integrity...")

    val_train = validate_dataset(df_train)
    val_val = validate_dataset(df_val)
    val_test = validate_dataset(df_test)

    if progress_cb:
        progress_cb(88, "Fitting imputer & scaler strictly on training split...")

    preprocessor = EstraPreprocessor(
        imputation_strategy=imputation_strategy,
        scaling_strategy=scaling_strategy,
        include_missing_indicators=include_missing_indicators,
    )
    preprocessor.fit(df_train)

    X_train, y_train, meta_train = preprocessor.transform(df_train)
    X_val, y_val, meta_val = preprocessor.transform(df_val)
    X_test, y_test, meta_test = preprocessor.transform(df_test)

    if progress_cb:
        progress_cb(94, "Saving preprocessing pipeline and split tensors...")

    metadata = {
        "dataset_scope": dataset_scope,
        "max_patients": max_patients,
        "random_state": random_state,
        "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "imputation_strategy": imputation_strategy,
        "scaling_strategy": scaling_strategy,
        "include_missing_indicators": include_missing_indicators,
        "feature_count": len(preprocessor.feature_names),
        "feature_names": preprocessor.feature_names,
        "split_summary": split_summary,
        "validation": {"train": val_train, "val": val_val, "test": val_test},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    save_preprocessing_pipeline(preprocessor, metadata)

    splits_bundle = {
        "X_train": X_train,
        "y_train": y_train.to_numpy(dtype=np.int32),
        "meta_train": meta_train,
        "X_val": X_val,
        "y_val": y_val.to_numpy(dtype=np.int32),
        "meta_val": meta_val,
        "X_test": X_test,
        "y_test": y_test.to_numpy(dtype=np.int32),
        "meta_test": meta_test,
        "feature_names": preprocessor.feature_names,
    }
    joblib.dump(splits_bundle, PREPROCESSED_SPLITS_CACHE_PATH, compress=3)

    # Save tabular preprocessing summary CSV
    summary_rows = []
    for sp in ("train", "val", "test"):
        v = metadata["validation"][sp]
        s = split_summary[sp]
        summary_rows.append(
            {
                "split": sp,
                "patients": s["patients"],
                "sepsis_patients": s["sepsis_patients"],
                "observations": v["rows"],
                "sepsis_positive_obs": v["sepsis_positive_rows"],
                "sepsis_negative_obs": v["sepsis_negative_rows"],
                "missing_pct_before_impute": v["missing_pct"],
                "infinite_values": v["infinite_values"],
                "duplicate_patient_hours": v["duplicate_patient_hours"],
                "sepsis_label_valid": v["sepsis_label_valid"],
            }
        )
    pd.DataFrame(summary_rows).to_csv(REPORTS_DIR / "preprocessing_summary.csv", index=False)

    if progress_cb:
        progress_cb(100, "Preprocessing complete and artifacts saved.")

    LOGGER.info("Preprocessing completed in %.2fs", metadata["elapsed_seconds"])
    return metadata
