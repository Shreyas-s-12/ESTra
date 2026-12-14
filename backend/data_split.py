"""Reproducible 70:30 patient-level stratified splitting preserving Training Set A and B separately."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.data_loader import resolve_patient_file
from backend.dataset_manager import get_patient_index
from backend.utils import get_logger
from config import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_SPLIT_RATIOS,
    PATIENT_SPLITS_PATH,
    SPLIT_ASSIGNMENTS_CSV,
    SPLIT_METADATA_JSON,
    SPLIT_RATIO_TOLERANCE,
    SPLIT_SUMMARY_CSV,
    SPLITS_TEST_A_DIR,
    SPLITS_TEST_B_DIR,
    SPLITS_TRAIN_A_DIR,
    SPLITS_TRAIN_B_DIR,
    ensure_app_directories,
)

LOGGER = get_logger("ESTra.DataSplit")


def validate_split_ratios(
    train_ratio: float,
    test_ratio: float,
    tol: float = SPLIT_RATIO_TOLERANCE,
) -> Tuple[float, float]:
    """Validate that train and test split ratios are strictly positive and sum to 1.0 within tolerance."""
    tr = round(float(train_ratio), 6)
    te = round(float(test_ratio), 6)

    if tr <= 0.0 or te <= 0.0:
        raise ValueError(
            f"All split ratios must be strictly positive (> 0.0): Train={tr:.2f}, Test={te:.2f}."
        )

    total = tr + te
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"Train + Test ratios must sum to 1.0 (currently {total:.2f}: Train={tr:.2f}, Test={te:.2f})."
        )
    return tr, te


def _split_one_dataset_70_30(
    sub_df: pd.DataFrame,
    train_ratio: float,
    test_ratio: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split a single dataset's patients into train and test at patient level."""
    sub_df = sub_df.copy()
    vc = sub_df["sepsis_positive"].value_counts()
    can_stratify = len(vc) >= 2 and int(vc.min()) >= 2
    strat_arg = sub_df["sepsis_positive"] if can_stratify else None
    note = "stratified_by_patient_sepsis_status" if can_stratify else "unstratified_insufficient_minority_class"

    train_df, test_df = train_test_split(
        sub_df,
        test_size=test_ratio,
        train_size=train_ratio,
        stratify=strat_arg,
        random_state=random_state,
    )
    return train_df.assign(split="train"), test_df.assign(split="test"), note


def _clear_csv_dir(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.csv"):
        f.unlink()


def _copy_batch(items: List[Tuple[str, str]]) -> int:
    copied = 0
    for src, dst in items:
        shutil.copy2(src, dst)
        copied += 1
    return copied


def export_split_patient_csvs(
    splits_df: pd.DataFrame,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, int]:
    """Copy original patient CSVs into dataset/splits/{training,testing}/{training_setA,training_setB}."""
    ensure_app_directories()
    dir_map = {
        ("train", "Training Set A"): SPLITS_TRAIN_A_DIR,
        ("train", "Training Set B"): SPLITS_TRAIN_B_DIR,
        ("test", "Training Set A"): SPLITS_TEST_A_DIR,
        ("test", "Training Set B"): SPLITS_TEST_B_DIR,
    }
    for folder in dir_map.values():
        _clear_csv_dir(folder)

    copy_items: List[Tuple[str, str]] = []
    for row in splits_df.itertuples(index=False):
        pid = str(row.patient_id)
        ds = str(row.dataset)
        sp = str(row.split)
        src_path, _ = resolve_patient_file(ds, pid)
        dst_path = dir_map[(sp, ds)] / f"{pid}.csv"
        copy_items.append((str(src_path), str(dst_path)))

    chunk_size = 1000
    chunks = [copy_items[i : i + chunk_size] for i in range(0, len(copy_items), chunk_size)]
    total_copied = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_copy_batch, ch) for ch in chunks]
        for idx, fut in enumerate(as_completed(futures), start=1):
            total_copied += fut.result()
            if progress_cb:
                progress_cb(
                    min(99, int(100 * idx / max(1, len(chunks)))),
                    f"Exporting split CSV files: {total_copied:,}/{len(copy_items):,}",
                )

    counts = {
        "train_A": len(list(SPLITS_TRAIN_A_DIR.glob("*.csv"))),
        "test_A": len(list(SPLITS_TEST_A_DIR.glob("*.csv"))),
        "train_B": len(list(SPLITS_TRAIN_B_DIR.glob("*.csv"))),
        "test_B": len(list(SPLITS_TEST_B_DIR.glob("*.csv"))),
        "total_copied": total_copied,
    }
    return counts


def _block_stats(df: pd.DataFrame) -> Dict[str, int]:
    if df.empty:
        return {
            "patients": 0,
            "sepsis_patients": 0,
            "non_sepsis_patients": 0,
            "observations": 0,
            "sepsis_obs": 0,
            "non_sepsis_obs": 0,
        }
    obs = int(df["observations"].sum())
    sep_obs = int(df["sepsis_pos_obs"].sum())
    sep_pts = int((df["sepsis_positive"] == 1).sum())
    tot_pts = int(len(df))
    return {
        "patients": tot_pts,
        "sepsis_patients": sep_pts,
        "non_sepsis_patients": tot_pts - sep_pts,
        "observations": obs,
        "sepsis_obs": sep_obs,
        "non_sepsis_obs": obs - sep_obs,
    }


def summarize_splits(splits_df: pd.DataFrame) -> Dict[str, Any]:
    """Return detailed patient and sepsis counts for Combined Train/Test plus A and B separately."""
    summary: Dict[str, Any] = {}
    for sp in ("train", "test"):
        summary[sp] = _block_stats(splits_df[splits_df["split"] == sp])

    set_a = splits_df[splits_df["dataset"] == "Training Set A"]
    set_b = splits_df[splits_df["dataset"] == "Training Set B"]
    summary["by_source"] = {
        "Training Set A": {
            "original": _block_stats(set_a),
            "train": _block_stats(set_a[set_a["split"] == "train"]),
            "test": _block_stats(set_a[set_a["split"] == "test"]),
        },
        "Training Set B": {
            "original": _block_stats(set_b),
            "train": _block_stats(set_b[set_b["split"] == "train"]),
            "test": _block_stats(set_b[set_b["split"] == "test"]),
        },
    }
    return summary


def create_patient_splits(
    dataset_scope: str = "Combined (A + B)",
    train_ratio: float = DEFAULT_SPLIT_RATIOS["train"],
    test_ratio: float = DEFAULT_SPLIT_RATIOS["test"],
    random_state: int = DEFAULT_RANDOM_SEED,
    max_patients: Optional[int] = None,
    save: bool = True,
    export_csvs: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> pd.DataFrame:
    """Create reproducible 70:30 patient-level Train/Test splits preserving Set A and Set B separately."""
    train_ratio, test_ratio = validate_split_ratios(train_ratio, test_ratio)

    idx_df = get_patient_index().copy()
    if dataset_scope in ("Training Set A", "Training Set B"):
        idx_df = idx_df[idx_df["dataset"] == dataset_scope].copy()

    if idx_df.empty:
        raise ValueError(f"No patients available for dataset scope '{dataset_scope}'.")

    if max_patients is not None and 0 < max_patients < len(idx_df):
        strat_key = idx_df["dataset"].astype(str) + "_" + idx_df["sepsis_positive"].astype(str)
        idx_df, _ = train_test_split(
            idx_df,
            train_size=max_patients,
            stratify=strat_key,
            random_state=random_state,
        )
        idx_df = idx_df.copy()

    parts: List[pd.DataFrame] = []
    strat_notes: Dict[str, str] = {}
    for ds_name in ("Training Set A", "Training Set B"):
        sub = idx_df[idx_df["dataset"] == ds_name]
        if sub.empty:
            continue
        tr_sub, te_sub, note = _split_one_dataset_70_30(sub, train_ratio, test_ratio, random_state)
        parts.extend([tr_sub, te_sub])
        strat_notes[ds_name] = note

    splits_df = pd.concat(parts, ignore_index=True)

    # Strict invariants verification (zero overlap, exact count preservation)
    train_ids = set(splits_df[splits_df["split"] == "train"]["patient_id"])
    test_ids = set(splits_df[splits_df["split"] == "test"]["patient_id"])
    if not train_ids.isdisjoint(test_ids):
        overlap = train_ids.intersection(test_ids)
        raise AssertionError(f"Patient leakage detected: {len(overlap)} patients in both train and test!")
    if splits_df["patient_id"].nunique() != len(idx_df):
        raise AssertionError(
            f"Patient count mismatch: splits={splits_df['patient_id'].nunique()} vs source={len(idx_df)}"
        )

    summary = summarize_splits(splits_df)

    if save:
        ensure_app_directories()
        splits_df.to_csv(PATIENT_SPLITS_PATH, index=False)
        splits_df.to_csv(SPLIT_ASSIGNMENTS_CSV, index=False)

        export_counts: Dict[str, int] = {}
        if export_csvs:
            export_counts = export_split_patient_csvs(splits_df, progress_cb=progress_cb)

        summary_rows = []
        for label, blk in [
            ("Training Set A — Original", summary["by_source"]["Training Set A"]["original"]),
            ("Training Set A — Training (70%)", summary["by_source"]["Training Set A"]["train"]),
            ("Training Set A — Testing (30%)", summary["by_source"]["Training Set A"]["test"]),
            ("Training Set B — Original", summary["by_source"]["Training Set B"]["original"]),
            ("Training Set B — Training (70%)", summary["by_source"]["Training Set B"]["train"]),
            ("Training Set B — Testing (30%)", summary["by_source"]["Training Set B"]["test"]),
            ("Combined Training (A + B)", summary["train"]),
            ("Combined Testing (A + B)", summary["test"]),
        ]:
            summary_rows.append({"group": label, **blk})
        pd.DataFrame(summary_rows).to_csv(SPLIT_SUMMARY_CSV, index=False)

        split_meta = {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_scope": dataset_scope,
            "random_state": random_state,
            "split_ratios": {"train": train_ratio, "test": test_ratio},
            "stratification": strat_notes,
            "invariants": {
                "zero_patient_overlap": True,
                "every_patient_assigned_once": True,
                "total_patients_preserved": int(len(splits_df)),
            },
            "exported_csv_counts": export_counts,
            "summary": summary,
        }
        with open(SPLIT_METADATA_JSON, "w", encoding="utf-8") as fh:
            json.dump(split_meta, fh, indent=2)

        LOGGER.info(
            "Saved 70:30 patient splits (%s): train=%d, test=%d | exported=%s",
            dataset_scope,
            summary["train"]["patients"],
            summary["test"]["patients"],
            export_counts,
        )

    return splits_df
