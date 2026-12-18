"""Feature preparation and anti-leakage separation for ESTra."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from config import CLINICAL_COLUMNS, TARGET_COLUMN

METADATA_COLUMNS: List[str] = ["PatientID", "Hour", "Dataset"]


def prepare_feature_matrix(
    df: pd.DataFrame,
    include_missing_indicators: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.Series], pd.DataFrame]:
    """Separate predictor matrix X, target y (if present), and metadata without leakage."""
    missing_predictors = [c for c in CLINICAL_COLUMNS if c not in df.columns]
    if missing_predictors:
        raise ValueError(f"Input DataFrame missing predictors: {missing_predictors}")

    X = df[CLINICAL_COLUMNS].astype(np.float32).copy()

    if include_missing_indicators:
        for col in CLINICAL_COLUMNS:
            X[f"{col}_isna"] = df[col].isna().astype(np.float32)

    assert TARGET_COLUMN not in X.columns, "Target variable SepsisLabel must never be an input feature!"

    y = df[TARGET_COLUMN].astype(np.int32).copy() if TARGET_COLUMN in df.columns else None
    meta_cols = [c for c in METADATA_COLUMNS if c in df.columns]
    meta = df[meta_cols].copy()
    return X, y, meta


def generate_horizon_targets(
    df_patient: pd.DataFrame,
    horizon_hours: int = 6,
) -> pd.DataFrame:
    """Derive non-destructive 6-hour and 12-hour early-warning target horizons from SepsisLabel.

    Note: In PhysioNet 2019, native `SepsisLabel` is already shifted 6 hours prior to clinical
    onset (`t >= t_sepsis - 6`). For research horizon evaluation (e.g. `horizon_hours=12`),
    this extends the early-warning positive window causally backward without altering raw files.
    """
    if df_patient.empty or TARGET_COLUMN not in df_patient.columns:
        raise ValueError("Patient DataFrame must contain non-empty observations and SepsisLabel.")
    work = df_patient.sort_values("Hour").reset_index(drop=True) if "Hour" in df_patient.columns else df_patient.reset_index(drop=True)
    y_native = work[TARGET_COLUMN].to_numpy(dtype=np.int32)
    extra_lead = max(0, int(horizon_hours) - 6)
    y_horizon = y_native.copy()
    if extra_lead > 0 and (y_native == 1).any():
        first_pos_idx = int(np.where(y_native == 1)[0][0])
        lead_start = max(0, first_pos_idx - extra_lead)
        y_horizon[lead_start:] = np.maximum(y_horizon[lead_start:], 1)
    return pd.DataFrame(
        {
            "Hour": work["Hour"].to_numpy(dtype=int) if "Hour" in work.columns else np.arange(1, len(work) + 1),
            "SepsisLabel_6h_Native": y_native,
            f"SepsisLabel_{int(horizon_hours)}h": y_horizon,
        }
    )
