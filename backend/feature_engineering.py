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
