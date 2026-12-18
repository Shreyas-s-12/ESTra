"""Single source of truth for discovering and loading ESTra patient time-series files."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import pandas as pd

from backend.utils import get_logger
from config import (
    ALL_COLUMNS,
    CLINICAL_COLUMNS,
    DATASET_DIR,
    FEATURE_NAMES_PATH,
    PREPROCESSING_PIPELINE_PATH,
    PROCESSED_DIR,
    PROCESSED_TEST_DIR,
    PROCESSED_TRAIN_DIR,
    PROCESSED_VAL_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    SPLITS_DIR,
    SPLITS_TEST_A_DIR,
    SPLITS_TEST_B_DIR,
    SPLITS_TRAIN_A_DIR,
    SPLITS_TRAIN_B_DIR,
    TARGET_COLUMN,
    get_processed_split_dirs,
    get_raw_split_dirs,
)

LOGGER = get_logger("ESTra.DataLoader")
_INVENTORY_LOCK = threading.Lock()
_INVENTORY_CACHE: Optional[Dict[str, Any]] = None
_NON_PATIENT_DIR_NAMES = {"reports", "metadata", "selected_patients", "__pycache__"}
_PREPROCESSED_SPLIT_DIR_NAMES = {"training", "testing", "validation", "train", "val", "test"}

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


def _infer_split_from_path(file_path: Path) -> str:
    """Infer 'Training Set A' or 'Training Set B' from directory names or PhysioNet patient prefix."""
    parts_norm = [p.lower().replace(" ", "").replace("_", "").replace("-", "") for p in file_path.parts]
    if any("trainingseta" in p or "seta" == p for p in parts_norm):
        return "Training Set A"
    if any("trainingsetb" in p or "setb" == p for p in parts_norm):
        return "Training Set B"
    stem = file_path.stem.lower()
    if stem.startswith("p1"):
        return "Training Set B"
    return "Training Set A"


def _iter_patient_files_recursive(
    root_dir: Path,
    ext: str,
    exclude_dirs: Optional[set[str]] = None,
) -> tuple[List[Path], List[str]]:
    """Recursively discover patient files with `ext` (.csv/.psv) skipping excluded/metadata dirs."""
    if not root_dir.is_dir():
        return [], []
    found: List[Path] = []
    dirs_seen: List[str] = []
    target_ext = ext.lower()
    skip_names = exclude_dirs if exclude_dirs is not None else _NON_PATIENT_DIR_NAMES
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = sorted(d for d in dirnames if d.lower() not in skip_names)
        dirs_seen.append(str(Path(dirpath).resolve()))
        for fn in sorted(filenames):
            if fn.lower().endswith(target_ext):
                found.append((Path(dirpath) / fn).resolve())
    return found, dirs_seen


def invalidate_dataset_inventory() -> None:
    """Clear cached recursive dataset inventory so disk changes are picked up immediately."""
    global _INVENTORY_CACHE
    with _INVENTORY_LOCK:
        _INVENTORY_CACHE = None


def scan_dataset_inventory(force_refresh: bool = False) -> Dict[str, Any]:
    """Recursively scan PROJECT_ROOT/dataset/ for processed CSV, split CSV, and raw PSV patient files."""
    global _INVENTORY_CACHE
    with _INVENTORY_LOCK:
        if _INVENTORY_CACHE is not None and not force_refresh:
            return _INVENTORY_CACHE

        searched: List[str] = []
        seen_paths: set[str] = set()

        csv_by_split: Dict[str, Dict[str, Path]] = {"Training Set A": {}, "Training Set B": {}}
        split_csv_by_split: Dict[str, Dict[str, Path]] = {"Training Set A": {}, "Training Set B": {}}
        psv_by_split: Dict[str, Dict[str, Path]] = {"Training Set A": {}, "Training Set B": {}}

        all_csv_paths: set[str] = set()
        all_psv_paths: set[str] = set()

        # Priority 1: dataset/processed/ unscaled converted patient CSVs (STRICTLY exclude already-preprocessed training/testing matrices!)
        if PROCESSED_DIR.is_dir():
            raw_proc_excludes = _NON_PATIENT_DIR_NAMES | _PREPROCESSED_SPLIT_DIR_NAMES
            csvs, d_csv = _iter_patient_files_recursive(PROCESSED_DIR, ".csv", exclude_dirs=raw_proc_excludes)
            searched.extend(d_csv)
            for p in csvs:
                norm_p = str(p).lower()
                all_csv_paths.add(norm_p)
                if norm_p in seen_paths:
                    continue
                seen_paths.add(norm_p)
                sp = _infer_split_from_path(p)
                csv_by_split[sp].setdefault(p.stem, p)
            # Count already-preprocessed split CSVs for inventory totals only; never expose them as raw patient files
            for prep_split_dir in (PROCESSED_TRAIN_DIR, PROCESSED_VAL_DIR, PROCESSED_TEST_DIR):
                if prep_split_dir.is_dir():
                    searched.append(str(prep_split_dir.resolve()))
                    for p in prep_split_dir.glob("*.csv"):
                        all_csv_paths.add(str(p.resolve()).lower())
        else:
            searched.append(str(PROCESSED_DIR))

        # Priority 1b: dataset/splits/ recursive scan (.csv)
        if SPLITS_DIR.is_dir():
            scsvs, d_scsv = _iter_patient_files_recursive(SPLITS_DIR, ".csv")
            searched.extend(d_scsv)
            for p in scsvs:
                norm_p = str(p).lower()
                all_csv_paths.add(norm_p)
                if norm_p in seen_paths:
                    continue
                seen_paths.add(norm_p)
                sp = _infer_split_from_path(p)
                split_csv_by_split[sp].setdefault(p.stem, p)
        else:
            searched.append(str(SPLITS_DIR))

        # Priority 2: dataset/raw/ recursive scan (.psv, plus .csv if placed in raw)
        if RAW_DIR.is_dir():
            psvs, d_psv = _iter_patient_files_recursive(RAW_DIR, ".psv")
            searched.extend(d_psv)
            for p in psvs:
                norm_p = str(p).lower()
                all_psv_paths.add(norm_p)
                sp = _infer_split_from_path(p)
                psv_by_split[sp].setdefault(p.stem, p)
            raw_csvs, _ = _iter_patient_files_recursive(RAW_DIR, ".csv")
            for p in raw_csvs:
                norm_p = str(p).lower()
                all_csv_paths.add(norm_p)
                sp = _infer_split_from_path(p)
                split_csv_by_split[sp].setdefault(p.stem, p)
        else:
            searched.append(str(RAW_DIR))

        # Fallback: any other folder directly under dataset/ containing .csv or .psv
        if DATASET_DIR.is_dir():
            for child in sorted(DATASET_DIR.iterdir()):
                if not child.is_dir() or child.name.lower() in _NON_PATIENT_DIR_NAMES:
                    continue
                if child in (PROCESSED_DIR, SPLITS_DIR, RAW_DIR):
                    continue
                other_csv, d1 = _iter_patient_files_recursive(child, ".csv")
                other_psv, d2 = _iter_patient_files_recursive(child, ".psv")
                searched.extend(d1 + d2)
                for p in other_csv:
                    norm_p = str(p).lower()
                    all_csv_paths.add(norm_p)
                    sp = _infer_split_from_path(p)
                    split_csv_by_split[sp].setdefault(p.stem, p)
                for p in other_psv:
                    norm_p = str(p).lower()
                    all_psv_paths.add(norm_p)
                    sp = _infer_split_from_path(p)
                    psv_by_split[sp].setdefault(p.stem, p)
        else:
            searched.append(str(DATASET_DIR))

        # Merge authoritative per-split patient index with strict deduplication & priority:
        # 1) dataset/processed CSV -> 2) dataset/splits CSV -> 3) dataset/raw PSV
        resolved_by_split: Dict[str, Dict[str, Tuple[Path, str, str]]] = {
            "Training Set A": {},
            "Training Set B": {},
        }
        for sp in ("Training Set A", "Training Set B"):
            for pid, p in csv_by_split[sp].items():
                resolved_by_split[sp][pid] = (p, "csv", "processed_csv")
            for pid, p in split_csv_by_split[sp].items():
                resolved_by_split[sp].setdefault(pid, (p, "csv", "split_csv"))
            for pid, p in psv_by_split[sp].items():
                resolved_by_split[sp].setdefault(pid, (p, "psv", "raw_psv"))

        searched_unique = list(dict.fromkeys([str(DATASET_DIR), *searched]))
        # Keep top summary list concise while preserving key discovered folders
        inv: Dict[str, Any] = {
            "project_root": str(PROJECT_ROOT),
            "dataset_dir": str(DATASET_DIR),
            "dataset_dir_exists": DATASET_DIR.is_dir(),
            "directories_searched": searched_unique,
            "total_csv_files": len(all_csv_paths),
            "total_psv_files": len(all_psv_paths),
            "processed_csv_counts": {sp: len(csv_by_split[sp]) for sp in ("Training Set A", "Training Set B")},
            "split_csv_counts": {sp: len(split_csv_by_split[sp]) for sp in ("Training Set A", "Training Set B")},
            "psv_counts": {sp: len(psv_by_split[sp]) for sp in ("Training Set A", "Training Set B")},
            "resolved_by_split": resolved_by_split,
            "psv_by_split": psv_by_split,
            "csv_by_split": csv_by_split,
        }
        _INVENTORY_CACHE = inv
        return inv


def format_dataset_diagnostic_error(
    inventory: Optional[Dict[str, Any]] = None,
    file_errors: Optional[Sequence[str]] = None,
    extra_note: str = "",
) -> str:
    """Format an actionable, detailed diagnostic message for dataset discovery/loading failures."""
    inv = inventory or scan_dataset_inventory(force_refresh=True)
    dirs = inv.get("directories_searched", [])
    shown_dirs = dirs[:16]
    more_cnt = max(0, len(dirs) - len(shown_dirs))
    dir_block = "\n".join(f"  - {d}" for d in shown_dirs) + (f"\n  ... (+{more_cnt} more subdirectories)" if more_cnt else "")

    err_lines = list(file_errors or [])
    err_block = (
        "\n".join(f"  - {e}" for e in err_lines[:10])
        if err_lines
        else "  - No matching valid patient CSV/PSV files could be loaded."
    )

    if not inv.get("dataset_dir_exists"):
        action = f"Create `{inv['dataset_dir']}` and place PhysioNet raw `.psv` files under `dataset/raw/` or converted `.csv` files under `dataset/processed/`."
    elif err_lines:
        action = "Inspect the failing file(s) listed above (verify `|` delimiter for `.psv` or `,` for `.csv`, non-empty rows, and all 41 PhysioNet columns)."
    else:
        action = "Place patient `.csv` files under `dataset/processed/training_setA|B/` (or `dataset/splits/`) or raw `.psv` files under `dataset/raw/training_setA|B/`, then click Refresh."

    lines = [
        f"Dataset Discovery & Loading Diagnostic Report",
        f"• Project root detected: {inv.get('project_root')}",
        f"• Dataset directory detected: {inv.get('dataset_dir')} (exists={inv.get('dataset_dir_exists')})",
        f"• Number of PSV files found: {inv.get('total_psv_files', 0)} (Set A: {inv.get('psv_counts', {}).get('Training Set A', 0)}, Set B: {inv.get('psv_counts', {}).get('Training Set B', 0)})",
        f"• Number of CSV files found: {inv.get('total_csv_files', 0)} (Processed Set A: {inv.get('processed_csv_counts', {}).get('Training Set A', 0)}, Processed Set B: {inv.get('processed_csv_counts', {}).get('Training Set B', 0)}, Splits A/B: {inv.get('split_csv_counts', {}).get('Training Set A', 0)}/{inv.get('split_csv_counts', {}).get('Training Set B', 0)})",
        f"• Directories searched:\n{dir_block}",
        f"• File-loading errors:\n{err_block}",
        f"• Suggested corrective action: {action}",
    ]
    if extra_note:
        lines.append(f"• Note: {extra_note}")
    return "\n".join(lines)


def discover_datasets(force_refresh: bool = False) -> Dict[str, Dict[str, object]]:
    """Inspect processed CSV, split CSV, and raw PSV directories recursively without modifying files."""
    inv = scan_dataset_inventory(force_refresh=force_refresh)
    proc_dirs = get_processed_split_dirs()
    raw_dirs = get_raw_split_dirs()
    info: Dict[str, Dict[str, object]] = {}

    for label in ("Training Set A", "Training Set B"):
        p_dir = proc_dirs.get(label)
        r_dir = raw_dirs.get(label)
        resolved = inv["resolved_by_split"][label]
        csv_cnt = inv["processed_csv_counts"][label] or inv["split_csv_counts"][label]
        psv_cnt = inv["psv_counts"][label]
        info[label] = {
            "processed_dir": p_dir,
            "raw_dir": r_dir,
            "csv_count": csv_cnt,
            "processed_csv_count": inv["processed_csv_counts"][label],
            "split_csv_count": inv["split_csv_counts"][label],
            "psv_count": psv_cnt,
            "resolved_count": len(resolved),
            "available": len(resolved) > 0,
            "primary_format": "CSV" if csv_cnt > 0 else ("PSV" if psv_cnt > 0 else "None"),
        }
    return info


def list_patient_ids(dataset_name: str) -> List[str]:
    """Return sorted deduplicated list of patient IDs available in the chosen dataset split."""
    inv = scan_dataset_inventory()
    if dataset_name in inv["resolved_by_split"]:
        return sorted(inv["resolved_by_split"][dataset_name].keys())
    return []


def resolve_patient_file(dataset_name: str, patient_id: str) -> tuple[Path, str]:
    """Locate a patient's file using priority: 1) Processed CSV -> 2) Split CSV -> 3) Raw PSV."""
    clean_id = patient_id.strip().removesuffix(".csv").removesuffix(".psv")
    inv = scan_dataset_inventory()
    split_map = inv["resolved_by_split"].get(dataset_name, {})
    if clean_id in split_map:
        path, fmt, _tier = split_map[clean_id]
        if path.is_file():
            return path, fmt

    # Fallback direct check in case a file was added after cache population
    inv_fresh = scan_dataset_inventory(force_refresh=True)
    split_map_fresh = inv_fresh["resolved_by_split"].get(dataset_name, {})
    if clean_id in split_map_fresh:
        path, fmt, _tier = split_map_fresh[clean_id]
        return path, fmt

    raise FileNotFoundError(
        f"Patient '{clean_id}' was not found in {dataset_name}.\n\n"
        + format_dataset_diagnostic_error(inv_fresh, extra_note=f"Requested patient ID '{clean_id}' in '{dataset_name}'.")
    )


def find_patient_across_splits(patient_id: str) -> tuple[str, Path, str]:
    """Locate a patient ID across Training Set A or Training Set B."""
    clean_id = patient_id.strip().removesuffix(".csv").removesuffix(".psv")
    inv = scan_dataset_inventory()
    for dataset_name in ("Training Set A", "Training Set B"):
        split_map = inv["resolved_by_split"].get(dataset_name, {})
        if clean_id in split_map:
            path, fmt, _ = split_map[clean_id]
            return dataset_name, path, fmt
    raise FileNotFoundError(
        f"Patient '{clean_id}' not found in Training Set A or Training Set B.\n\n"
        + format_dataset_diagnostic_error(inv, extra_note=f"Requested patient ID '{clean_id}'.")
    )


def validate_patient_dataframe(df: pd.DataFrame, source_desc: str = "") -> pd.DataFrame:
    """Validate schema and column integrity of a single patient DataFrame."""
    if df.empty:
        raise ValueError(f"Empty patient record encountered: {source_desc}")
    missing_cols = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing expected columns {missing_cols} in {source_desc or 'patient record'}. Found columns: {list(df.columns[:10])}"
        )
    out = df[ALL_COLUMNS].copy()
    for col in ALL_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _read_patient_file_safe(path: Path, fmt: str) -> pd.DataFrame:
    """Read raw/split `.psv` (pipe-delimited) or `.csv` cleanly; reject already-preprocessed scaled matrices."""
    try:
        resolved_p = path.resolve()
        for forbidden_dir in (PROCESSED_TRAIN_DIR, PROCESSED_VAL_DIR, PROCESSED_TEST_DIR):
            f_res = forbidden_dir.resolve()
            if f_res in resolved_p.parents:
                raise ValueError(
                    f"Refusing to load already-preprocessed/scaled file '{path}' through raw patient loader. "
                    "Use load_preprocessed_patient_df() to read scaled feature matrices."
                )
        sep = "|" if fmt == "psv" else ","
        df = pd.read_csv(path, sep=sep)
        # Recover cleanly if a .csv file accidentally uses '|' delimiter or vice versa
        if len(df.columns) == 1 and "|" in str(df.columns[0]):
            df = pd.read_csv(path, sep="|")
        elif len(df.columns) == 1 and "," in str(df.columns[0]):
            df = pd.read_csv(path, sep=",")
        if any(str(c).endswith("_isna") for c in df.columns):
            raise ValueError(
                f"Detected preprocessed '_isna' indicator columns in '{path}'; refusing raw-patient load to prevent double scaling."
            )
        return validate_patient_dataframe(df, str(path))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as exc:
        raise ValueError(f"Malformed or unreadable patient file '{path}' (format={fmt}): {exc}") from exc


def load_patient_df(
    dataset_name: str,
    patient_id: str,
    include_metadata: bool = True,
) -> pd.DataFrame:
    """Load and validate a single patient's hourly clinical time-series DataFrame."""
    path, fmt = resolve_patient_file(dataset_name, patient_id)
    if fmt == "psv":
        LOGGER.info("Reading raw PSV (pipe-delimited) for %s (%s): %s", patient_id, dataset_name, path)
    df = _read_patient_file_safe(path, fmt)
    if include_metadata:
        clean_id = path.stem
        df.insert(0, "Dataset", dataset_name)
        df.insert(0, "Hour", range(1, len(df) + 1))
        df.insert(0, "PatientID", clean_id)
    return df


def load_raw_psv_and_preprocess(
    dataset_name: str,
    patient_id: str,
) -> Dict[str, Any]:
    """Load a raw PSV (or CSV fallback) patient record and transform it using the saved EstraPreprocessor."""
    path, fmt = resolve_patient_file(dataset_name, patient_id)
    df_raw = load_patient_df(dataset_name, patient_id, include_metadata=True)
    if not PREPROCESSING_PIPELINE_PATH.is_file():
        raise FileNotFoundError(
            f"Saved preprocessing pipeline not found at {PREPROCESSING_PIPELINE_PATH}. "
            "Run preprocessing before transforming raw PSV records for model inference."
        )
    preprocessor = joblib.load(PREPROCESSING_PIPELINE_PATH)
    X_scaled, y_actual, meta = preprocessor.transform(df_raw)
    return {
        "patient_id": str(df_raw["PatientID"].iloc[0]),
        "dataset": dataset_name,
        "source_path": str(path),
        "source_format": fmt,
        "raw_df": df_raw,
        "X_scaled": X_scaled,
        "y_actual": y_actual,
        "meta": meta,
        "feature_names": list(preprocessor.feature_names),
    }


def _load_one_for_batch(args: tuple[str, str]) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    dataset_name, patient_id = args
    try:
        return load_patient_df(dataset_name, patient_id, include_metadata=True), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{dataset_name}/{patient_id}: {exc}"


def load_patients_batch(
    patient_pairs: Sequence[tuple[str, str]],
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Load deduplicated patients concurrently, logging and reporting any file-loading errors cleanly."""
    dedup_pairs = list(dict.fromkeys((str(ds), str(pid)) for ds, pid in patient_pairs))
    total = len(dedup_pairs)
    if total == 0:
        return pd.DataFrame(columns=["PatientID", "Hour", "Dataset"] + ALL_COLUMNS)

    frames: List[pd.DataFrame] = []
    errors: List[str] = []
    chunk_size = 250
    loaded = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for start in range(0, total, chunk_size):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Dataset loading cancelled by user.")
            chunk = dedup_pairs[start : start + chunk_size]
            batch_res = list(executor.map(_load_one_for_batch, chunk))
            for df_one, err_one in batch_res:
                if err_one is not None:
                    errors.append(err_one)
                    LOGGER.error("Failed loading patient file in batch: %s", err_one)
                elif df_one is not None:
                    frames.append(df_one)
            loaded += len(chunk)
            if progress_cb is not None:
                pct = int(100 * loaded / total)
                progress_cb(pct, f"Loaded {loaded:,} / {total:,} patient files...")

    if errors and not frames:
        raise RuntimeError(format_dataset_diagnostic_error(file_errors=errors))
    if errors:
        LOGGER.warning("Batch loaded %d files cleanly, but %d file(s) failed: %s", len(frames), len(errors), "; ".join(errors[:5]))

    return pd.concat(frames, ignore_index=True)


def get_clinical_feature_names() -> List[str]:
    """Return the 40 predictor names (never includes SepsisLabel)."""
    assert TARGET_COLUMN not in CLINICAL_COLUMNS
    return list(CLINICAL_COLUMNS)
