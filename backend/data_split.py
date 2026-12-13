"""Reproducible patient-level stratified splitting (Train / Validation / Test)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.dataset_manager import get_patient_index
from backend.utils import get_logger
from config import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_SPLIT_RATIOS,
    PATIENT_SPLITS_PATH,
    ensure_app_directories,
)

LOGGER = get_logger("ESTra.DataSplit")


def create_patient_splits(
    dataset_scope: str = "Combined (A + B)",
    train_ratio: float = DEFAULT_SPLIT_RATIOS["train"],
    val_ratio: float = DEFAULT_SPLIT_RATIOS["val"],
    test_ratio: float = DEFAULT_SPLIT_RATIOS["test"],
    random_state: int = DEFAULT_RANDOM_SEED,
    max_patients: Optional[int] = None,
    save: bool = True,
) -> pd.DataFrame:
    """Create reproducible patient-level Train/Val/Test splits with zero patient overlap."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0 (got {total_ratio:.4f}).")

    idx_df = get_patient_index().copy()
    if dataset_scope in ("Training Set A", "Training Set B"):
        idx_df = idx_df[idx_df["dataset"] == dataset_scope].copy()

    if idx_df.empty:
        raise ValueError(f"No patients available for dataset scope '{dataset_scope}'.")

    # Preserve source dataset + sepsis label in stratification key
    idx_df["strat_key"] = (
        idx_df["dataset"].astype(str) + "_" + idx_df["sepsis_positive"].astype(str)
    )

    if max_patients is not None and 0 < max_patients < len(idx_df):
        idx_df, _ = train_test_split(
            idx_df,
            train_size=max_patients,
            stratify=idx_df["strat_key"],
            random_state=random_state,
        )
        idx_df = idx_df.copy()

    # First split: train vs temp (val + test)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        idx_df,
        test_size=temp_ratio,
        stratify=idx_df["strat_key"],
        random_state=random_state,
    )

    # Second split: val vs test
    relative_test = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df["strat_key"],
        random_state=random_state,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    splits_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    splits_df = splits_df.drop(columns=["strat_key"])

    # Verify zero patient leakage across splits
    train_ids = set(train_df["patient_id"])
    val_ids = set(val_df["patient_id"])
    test_ids = set(test_df["patient_id"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    if save:
        ensure_app_directories()
        splits_df.to_csv(PATIENT_SPLITS_PATH, index=False)
        LOGGER.info(
            "Saved patient splits (%s): train=%d, val=%d, test=%d",
            dataset_scope,
            len(train_df),
            len(val_df),
            len(test_df),
        )
    return splits_df


def summarize_splits(splits_df: pd.DataFrame) -> Dict[str, Any]:
    """Return patient and sepsis counts per split."""
    summary: Dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        sub = splits_df[splits_df["split"] == split_name]
        summary[split_name] = {
            "patients": int(len(sub)),
            "sepsis_patients": int((sub["sepsis_positive"] == 1).sum()),
            "non_sepsis_patients": int((sub["sepsis_positive"] == 0).sum()),
            "observations": int(sub["observations"].sum()),
            "sepsis_obs": int(sub["sepsis_pos_obs"].sum()),
        }
    return summary
