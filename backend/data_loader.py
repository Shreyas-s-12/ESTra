"""Single source of truth for discovering and loading ESTra patient time-series files."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd

from backend.utils import get_logger
from config import (
    ALL_COLUMNS,
    CLINICAL_COLUMNS,
    TARGET_COLUMN,
    get_processed_split_dirs,
    get_raw_split_dirs,
)

LOGGER = get_logger("ESTra.DataLoader")


def discover_datasets() -> Dict[str, Dict[str, object]]:
    """Inspect processed CSV and raw PSV directories without modifying any files."""
    proc_dirs = get_processed_split_dirs()
    raw_dirs = get_raw_split_dirs()
    info: Dict[str, Dict[str, object]] = {}

    for label in ("Training Set A", "Training Set B"):
        p_dir = proc_dirs.get(label)
        r_dir = raw_dirs.get(label)
        csv_files = sorted(p_dir.glob("*.csv")) if p_dir and p_dir.is_dir() else []
        psv_files = sorted(r_dir.glob("*.psv")) if r_dir and r_dir.is_dir() else []
        info[label] = {
            "processed_dir": p_dir,
            "raw_dir": r_dir,
            "csv_count": len(csv_files),
            "psv_count": len(psv_files),
            "available": len(csv_files) > 0 or len(psv_files) > 0,
            "primary_format": "CSV" if len(csv_files) > 0 else ("PSV" if len(psv_files) > 0 else "None"),
        }
    return info


def list_patient_ids(dataset_name: str) -> List[str]:
    """Return sorted list of patient IDs available in the chosen dataset split."""
    proc_dirs = get_processed_split_dirs()
    proc_dir = proc_dirs.get(dataset_name)
    if proc_dir and proc_dir.is_dir():
        ids = [p.stem for p in sorted(proc_dir.glob("*.csv"))]
        if ids:
            return ids

    raw_dirs = get_raw_split_dirs()
    raw_dir = raw_dirs.get(dataset_name)
    if raw_dir and raw_dir.is_dir():
        return [p.stem for p in sorted(raw_dir.glob("*.psv"))]
    return []


def resolve_patient_file(dataset_name: str, patient_id: str) -> tuple[Path, str]:
    """Locate a patient's CSV file (or fallback PSV if CSV is missing)."""
    clean_id = patient_id.strip().removesuffix(".csv").removesuffix(".psv")
    proc_dirs = get_processed_split_dirs()
    proc_dir = proc_dirs.get(dataset_name)
    if proc_dir and proc_dir.is_dir():
        csv_path = proc_dir / f"{clean_id}.csv"
        if csv_path.is_file():
            return csv_path, "csv"

    raw_dirs = get_raw_split_dirs()
    raw_dir = raw_dirs.get(dataset_name)
    if raw_dir and raw_dir.is_dir():
        psv_path = raw_dir / f"{clean_id}.psv"
        if psv_path.is_file():
            return psv_path, "psv"

    raise FileNotFoundError(
        f"Patient '{clean_id}' was not found in {dataset_name}."
    )


def find_patient_across_splits(patient_id: str) -> tuple[str, Path, str]:
    """Locate a patient ID across Training Set A or Training Set B."""
    for dataset_name in ("Training Set A", "Training Set B"):
        try:
            path, fmt = resolve_patient_file(dataset_name, patient_id)
            return dataset_name, path, fmt
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        f"Patient '{patient_id}' not found in Training Set A or Training Set B."
    )


def validate_patient_dataframe(df: pd.DataFrame, source_desc: str = "") -> pd.DataFrame:
    """Validate schema and column integrity of a single patient DataFrame."""
    missing_cols = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing expected columns {missing_cols} in {source_desc or 'patient record'}."
        )
    if df.empty:
        raise ValueError(f"Empty patient record encountered: {source_desc}")
    return df[ALL_COLUMNS].copy()


def load_patient_df(
    dataset_name: str,
    patient_id: str,
    include_metadata: bool = True,
) -> pd.DataFrame:
    """Load and validate a single patient's hourly clinical time-series DataFrame."""
    path, fmt = resolve_patient_file(dataset_name, patient_id)
    if fmt == "csv":
        df = pd.read_csv(path)
    else:
        LOGGER.info("Reading fallback PSV for %s (%s)", patient_id, dataset_name)
        df = pd.read_csv(path, sep="|")

    df = validate_patient_dataframe(df, str(path))
    if include_metadata:
        clean_id = path.stem
        df.insert(0, "Dataset", dataset_name)
        df.insert(0, "Hour", range(1, len(df) + 1))
        df.insert(0, "PatientID", clean_id)
    return df


def _load_one_for_batch(args: tuple[str, str]) -> pd.DataFrame:
    dataset_name, patient_id = args
    return load_patient_df(dataset_name, patient_id, include_metadata=True)


def load_patients_batch(
    patient_pairs: Sequence[tuple[str, str]],
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Load multiple patients concurrently into a single validated DataFrame."""
    total = len(patient_pairs)
    if total == 0:
        return pd.DataFrame(columns=["PatientID", "Hour", "Dataset"] + ALL_COLUMNS)

    frames: List[pd.DataFrame] = []
    chunk_size = 250
    loaded = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for start in range(0, total, chunk_size):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Dataset loading cancelled by user.")
            chunk = patient_pairs[start : start + chunk_size]
            batch_dfs = list(executor.map(_load_one_for_batch, chunk))
            frames.extend(batch_dfs)
            loaded += len(chunk)
            if progress_cb is not None:
                pct = int(100 * loaded / total)
                progress_cb(pct, f"Loaded {loaded:,} / {total:,} patient files...")

    combined = pd.concat(frames, ignore_index=True)
    return combined


def get_clinical_feature_names() -> List[str]:
    """Return the 40 predictor names (never includes SepsisLabel)."""
    assert TARGET_COLUMN not in CLINICAL_COLUMNS
    return list(CLINICAL_COLUMNS)
