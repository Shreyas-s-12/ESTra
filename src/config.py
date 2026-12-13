"""Configuration and shared constants for the ESTra dataset pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
REPORTS_DIR = DATASET_DIR / "reports"

# Project workspace directories
SRC_DIR = BASE_DIR / "src"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
APP_DIR = BASE_DIR / "app"

# Mapping of split label -> (candidate raw folder names, processed folder name)
SPLIT_CONFIG = {
    "Training Set A": {
        "raw_candidates": ["training_setA", "training_set A"],
        "processed_folder": "training_setA",
        "key": "training_setA",
    },
    "Training Set B": {
        "raw_candidates": ["training_setB", "training_set B"],
        "processed_folder": "training_setB",
        "key": "training_setB",
    },
}

# Canonical PhysioNet 2019 clinical + target columns (41 total: 40 clinical/ICU + SepsisLabel)
CLINICAL_COLUMNS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets", "Age", "Gender", "Unit1", "Unit2",
    "HospAdmTime", "ICULOS",
]
TARGET_COLUMN = "SepsisLabel"
ALL_COLUMNS = CLINICAL_COLUMNS + [TARGET_COLUMN]

EXCEL_REPORT_PATH = REPORTS_DIR / "ESTra_Dataset_Analysis.xlsx"
DATASET_SUMMARY_CSV = REPORTS_DIR / "dataset_summary.csv"
MISSING_VALUES_CSV = REPORTS_DIR / "missing_values.csv"
PATIENT_SUMMARY_CSV = REPORTS_DIR / "patient_summary.csv"
CONVERSION_REPORT_CSV = REPORTS_DIR / "conversion_report.csv"


def resolve_raw_split_dir(split_name: str) -> Path:
    """Resolve the existing raw directory for a dataset split without modifying raw paths."""
    cfg = SPLIT_CONFIG[split_name]
    for candidate in cfg["raw_candidates"]:
        candidate_path = RAW_DIR / candidate
        if candidate_path.is_dir():
            return candidate_path
    raise FileNotFoundError(
        f"Could not find raw directory for {split_name} under {RAW_DIR}. "
        f"Tried: {cfg['raw_candidates']}"
    )


def ensure_project_directories() -> None:
    """Create all required project and output directories."""
    for directory in (
        PROCESSED_DIR,
        REPORTS_DIR,
        SRC_DIR,
        NOTEBOOKS_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        APP_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    for cfg in SPLIT_CONFIG.values():
        (PROCESSED_DIR / cfg["processed_folder"]).mkdir(parents=True, exist_ok=True)
