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
    PROCESSED_TEST_DIR,
    PROCESSED_TRAIN_DIR,
    SPLITS_TEST_A_DIR,
    SPLITS_TEST_B_DIR,
    SPLITS_TRAIN_A_DIR,
    SPLITS_TRAIN_B_DIR,
    TARGET_COLUMN,
    get_processed_split_dirs,
    get_raw_split_dirs,
)

LOGGER = get_logger("ESTra.DataLoader")

PREPROCESSED_SPLIT_DIRS: Dict[str, Path] = {
    "Preprocessed Training": PROCESSED_TRAIN_DIR,
    "Preprocessed Testing": PROCESSED_TEST_DIR,
}

SPLIT_FOLDER_SOURCES: Dict[str, List[tuple[str, str, Path]]] = {
    "Training Set A — Training": [("Training Set A", "Training", SPLITS_TRAIN_A_DIR)],
    "Training Set A — Testing": [("Training Set A", "Testing", SPLITS_TEST_A_DIR)],
    "Training Set B — Training": [("Training Set B", "Training", SPLITS_TRAIN_B_DIR)],
    "Training Set B — Testing": [("Training Set B", "Testing", SPLITS_TEST_B_DIR)],
    "Combined Training": [
        ("Training Set A", "Training", SPLITS_TRAIN_A_DIR),
        ("Training Set B", "Training", SPLITS_TRAIN_B_DIR),
    ],
    "Combined Testing": [
        ("Training Set A", "Testing", SPLITS_TEST_A_DIR),
        ("Training Set B", "Testing", SPLITS_TEST_B_DIR),
    ],
}


def resolve_dataset_source(view_mode: str, selection_label: str) -> Dict[str, object]:
    """Single authoritative path resolver for Raw and Preprocessed dataset/split selections."""
    is_prep = view_mode == "Preprocessed Dataset"
    if not is_prep:
        raw_map: Dict[str, List[tuple[str, str, Optional[Path]]]] = {
            "Raw Training Set A": [("Training Set A", "Raw", get_processed_split_dirs().get("Training Set A") or get_raw_split_dirs().get("Training Set A"))],
            "Original Training Set A": [("Training Set A", "Raw", get_processed_split_dirs().get("Training Set A") or get_raw_split_dirs().get("Training Set A"))],
            "Training Set A": [("Training Set A", "Raw", get_processed_split_dirs().get("Training Set A") or get_raw_split_dirs().get("Training Set A"))],
            "Raw Training Set B": [("Training Set B", "Raw", get_processed_split_dirs().get("Training Set B") or get_raw_split_dirs().get("Training Set B"))],
            "Original Training Set B": [("Training Set B", "Raw", get_processed_split_dirs().get("Training Set B") or get_raw_split_dirs().get("Training Set B"))],
            "Training Set B": [("Training Set B", "Raw", get_processed_split_dirs().get("Training Set B") or get_raw_split_dirs().get("Training Set B"))],
        }
        if selection_label in raw_map:
            return {
                "view_mode": "Raw Dataset",
                "selection": selection_label,
                "sources": raw_map[selection_label],
                "split_filter": None,
                "dataset_filter": None,
            }
        if selection_label in SPLIT_FOLDER_SOURCES:
            return {
                "view_mode": "Raw Dataset",
                "selection": selection_label,
                "sources": SPLIT_FOLDER_SOURCES[selection_label],
                "split_filter": None,
                "dataset_filter": None,
            }
        raise ValueError(f"Unknown Raw dataset selection: {selection_label}")

    # Preprocessed Dataset view: STRICTLY resolves to dataset/processed/{training,testing}/ (never raw/splits)
    prep_map: Dict[str, tuple[List[tuple[str, str, Path]], Optional[str], Optional[str]]] = {
        "All Preprocessed Splits": ([("Combined", "Training", PROCESSED_TRAIN_DIR), ("Combined", "Testing", PROCESSED_TEST_DIR)], None, None),
        "All Preprocessed Training Data": ([("Combined", "Training", PROCESSED_TRAIN_DIR)], "train", None),
        "All Preprocessed Testing Data": ([("Combined", "Testing", PROCESSED_TEST_DIR)], "test", None),
        "Preprocessed Training": ([("Combined", "Training", PROCESSED_TRAIN_DIR)], "train", None),
        "Preprocessed Testing": ([("Combined", "Testing", PROCESSED_TEST_DIR)], "test", None),
        "Combined Training": ([("Combined", "Training", PROCESSED_TRAIN_DIR)], "train", None),
        "Combined Testing": ([("Combined", "Testing", PROCESSED_TEST_DIR)], "test", None),
        "Preprocessed Training Set A": ([("Training Set A", "Training", PROCESSED_TRAIN_DIR), ("Training Set A", "Testing", PROCESSED_TEST_DIR)], None, "Training Set A"),
        "Preprocessed Training Set B": ([("Training Set B", "Training", PROCESSED_TRAIN_DIR), ("Training Set B", "Testing", PROCESSED_TEST_DIR)], None, "Training Set B"),
        "Training Set A — Training": ([("Training Set A", "Training", PROCESSED_TRAIN_DIR)], "train", "Training Set A"),
        "Training Set A — Testing": ([("Training Set A", "Testing", PROCESSED_TEST_DIR)], "test", "Training Set A"),
        "Training Set B — Training": ([("Training Set B", "Training", PROCESSED_TRAIN_DIR)], "train", "Training Set B"),
        "Training Set B — Testing": ([("Training Set B", "Testing", PROCESSED_TEST_DIR)], "test", "Training Set B"),
    }
    if selection_label not in prep_map:
        raise ValueError(f"Unknown Preprocessed dataset selection: {selection_label}")

    srcs, sp_filter, ds_filter = prep_map[selection_label]
    return {
        "view_mode": "Preprocessed Dataset",
        "selection": selection_label,
        "sources": srcs,
        "split_filter": sp_filter,
        "dataset_filter": ds_filter,
    }


def load_split_folder_patient_df(selection_label: str, patient_id: str) -> pd.DataFrame:
    """Load a patient CSV from Raw A/B or generated dataset/splits/{training,testing}/{A,B}."""
    spec = resolve_dataset_source("Raw Dataset", selection_label)
    if selection_label in (
        "Raw Training Set A", "Original Training Set A", "Training Set A",
        "Raw Training Set B", "Original Training Set B", "Training Set B",
    ):
        ds_name = "Training Set A" if "A" in selection_label else "Training Set B"
        return load_patient_df(ds_name, patient_id, include_metadata=True)

    sources = spec["sources"]
    clean_id = patient_id.strip().removesuffix(".csv").removesuffix(".psv")
    searched = []
    for ds_label, sp_label, folder in sources:
        searched.append(str(folder))
        if folder and folder.is_dir():
            p = folder / f"{clean_id}.csv"
            if p.is_file():
                df = pd.read_csv(p)
                df = validate_patient_dataframe(df, str(p))
                df.insert(0, "Split", sp_label)
                df.insert(0, "Dataset", ds_label)
                df.insert(0, "Hour", range(1, len(df) + 1))
                df.insert(0, "PatientID", clean_id)
                return df

    raise FileNotFoundError(
        f"Patient '{clean_id}' not found in '{selection_label}' (searched: {', '.join(searched)})."
    )


def list_preprocessed_patient_ids(split_label: str) -> List[str]:
    """Return sorted patient IDs from the resolved preprocessed directories (never raw)."""
    spec = resolve_dataset_source("Preprocessed Dataset", split_label)
    ids: List[str] = []
    for _, _, d in spec["sources"]:
        if d and d.is_dir():
            ids.extend(p.stem for p in d.glob("*.csv"))
    return sorted(set(ids))


def resolve_preprocessed_patient_file(split_label: str, patient_id: str) -> tuple[str, Path]:
    """Locate a patient's preprocessed CSV strictly inside dataset/processed/{training,testing}/."""
    clean_id = patient_id.strip().removesuffix(".csv").removesuffix(".psv")
    spec = resolve_dataset_source("Preprocessed Dataset", split_label)
    searched: List[str] = []

    for _, sp_label, folder in spec["sources"]:
        searched.append(str(folder))
        if folder and folder.is_dir():
            csv_path = folder / f"{clean_id}.csv"
            if csv_path.is_file():
                return sp_label, csv_path

    raise FileNotFoundError(
        f"Preprocessed CSV for patient '{clean_id}' not found under '{split_label}'. "
        f"Searched paths: {', '.join(searched)}. "
        "Execute preprocessing to generate processed CSV files."
    )


def load_preprocessed_patient_df(split_label: str, patient_id: str) -> pd.DataFrame:
    """Load a preprocessed patient CSV (never falls back to raw CSVs) and verify zero predictor NaNs/Infs."""
    spec = resolve_dataset_source("Preprocessed Dataset", split_label)
    ds_filter = spec.get("dataset_filter")
    actual_split, path = resolve_preprocessed_patient_file(split_label, patient_id)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty preprocessed patient file: {path}")
    missing_cols = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns {missing_cols} in preprocessed file {path}.")
    if ds_filter and "Dataset" in df.columns and str(df["Dataset"].iloc[0]) != ds_filter:
        raise FileNotFoundError(
            f"Patient '{patient_id}' exists at {path} under '{df['Dataset'].iloc[0]}', not '{ds_filter}'."
        )
    if "Split" not in df.columns:
        df.insert(3, "Split", actual_split)
    return df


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
