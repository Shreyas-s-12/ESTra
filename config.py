"""Centralized configuration and path discovery for the ESTra desktop application."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Dataset directories
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DIR: Path = DATASET_DIR / "raw"
PROCESSED_DIR: Path = DATASET_DIR / "processed"
SPLITS_DIR: Path = DATASET_DIR / "splits"
SAMPLE_DIR: Path = DATASET_DIR / "sample"
DATASET_REPORTS_DIR: Path = DATASET_DIR / "reports"

PROCESSED_TRAIN_DIR: Path = PROCESSED_DIR / "training"
PROCESSED_VAL_DIR: Path = PROCESSED_DIR / "validation"
PROCESSED_TEST_DIR: Path = PROCESSED_DIR / "testing"

SPLITS_TRAIN_DIR: Path = SPLITS_DIR / "training"
SPLITS_TRAIN_A_DIR: Path = SPLITS_TRAIN_DIR / "training_setA"
SPLITS_TRAIN_B_DIR: Path = SPLITS_TRAIN_DIR / "training_setB"
SPLITS_TEST_DIR: Path = SPLITS_DIR / "testing"
SPLITS_TEST_A_DIR: Path = SPLITS_TEST_DIR / "training_setA"
SPLITS_TEST_B_DIR: Path = SPLITS_TEST_DIR / "training_setB"
SPLITS_METADATA_DIR: Path = SPLITS_DIR / "metadata"
SPLIT_ASSIGNMENTS_CSV: Path = SPLITS_METADATA_DIR / "split_assignments.csv"
SPLIT_SUMMARY_CSV: Path = SPLITS_METADATA_DIR / "split_summary.csv"
SPLIT_METADATA_JSON: Path = SPLITS_METADATA_DIR / "split_metadata.json"

# Application directories
BACKEND_DIR: Path = PROJECT_ROOT / "backend"
UI_DIR: Path = PROJECT_ROOT / "ui"
MODELS_DIR: Path = PROJECT_ROOT / "models"
SAVED_MODELS_DIR: Path = MODELS_DIR / "saved"
MODEL_METADATA_DIR: Path = MODELS_DIR / "metadata"
PREPROCESSING_ARTIFACTS_DIR: Path = MODELS_DIR / "preprocessing"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
METRICS_DIR: Path = RESULTS_DIR / "metrics"
PREDICTIONS_DIR: Path = RESULTS_DIR / "predictions"
REPORTS_DIR: Path = RESULTS_DIR / "reports"

ASSETS_DIR: Path = PROJECT_ROOT / "assets"
ICONS_DIR: Path = ASSETS_DIR / "icons"
IMAGES_DIR: Path = ASSETS_DIR / "images"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# Dataset split discovery candidates (supports spaced or unspaced folder names)
SPLIT_CANDIDATES: Dict[str, List[str]] = {
    "Training Set A": ["training_setA", "training_set A", "training_set_A"],
    "Training Set B": ["training_setB", "training_set B", "training_set_B"],
}


def _norm_split_token(name: str) -> str:
    return name.lower().replace(" ", "").replace("_", "").replace("-", "")


def discover_split_dir(base_dir: Path, split_label: str) -> Path | None:
    """Return the first existing split directory under `base_dir` (direct or nested), or None."""
    if not base_dir.is_dir():
        return None
    for candidate in SPLIT_CANDIDATES.get(split_label, []):
        path = base_dir / candidate
        if path.is_dir():
            return path
    # Recursive fallback for nested layouts (e.g. dataset/raw/physionet/training_setA)
    targets = {_norm_split_token(c) for c in SPLIT_CANDIDATES.get(split_label, [])}
    for sub in sorted(p for p in base_dir.rglob("*") if p.is_dir()):
        if _norm_split_token(sub.name) in targets:
            return sub
    return None


def get_split_tree_dirs() -> Dict[str, Path | None]:
    """Auto-discover Training Set A/B split directories inside dataset/splits/."""
    return {
        label: discover_split_dir(SPLITS_DIR, label)
        for label in SPLIT_CANDIDATES
    }


def get_processed_split_dirs() -> Dict[str, Path | None]:
    """Auto-discover processed CSV directories for Training Set A and Training Set B."""
    return {
        label: discover_split_dir(PROCESSED_DIR, label)
        for label in SPLIT_CANDIDATES
    }


def get_raw_split_dirs() -> Dict[str, Path | None]:
    """Auto-discover raw PSV directories for Training Set A and Training Set B."""
    return {
        label: discover_split_dir(RAW_DIR, label)
        for label in SPLIT_CANDIDATES
    }


# Canonical PhysioNet 2019 clinical schema
VITAL_SIGN_COLUMNS: List[str] = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
]

LAB_COLUMNS: List[str] = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]

DEMOGRAPHIC_ICU_COLUMNS: List[str] = [
    "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS",
]

CLINICAL_COLUMNS: List[str] = (
    VITAL_SIGN_COLUMNS + LAB_COLUMNS + DEMOGRAPHIC_ICU_COLUMNS
)
TARGET_COLUMN: str = "SepsisLabel"
ALL_COLUMNS: List[str] = CLINICAL_COLUMNS + [TARGET_COLUMN]

VARIABLE_CATEGORIES: Dict[str, str] = {
    **{c: "Vital Signs" for c in VITAL_SIGN_COLUMNS},
    **{c: "Laboratory Measurements" for c in LAB_COLUMNS},
    **{c: "Demographic & ICU" for c in DEMOGRAPHIC_ICU_COLUMNS},
}

# Reproducibility & Primary 70:30 Split defaults
DEFAULT_RANDOM_SEED: int = 42
DEFAULT_SPLIT_RATIOS: Dict[str, float] = {
    "train": 0.70,
    "test": 0.30,
}
INTERNAL_VAL_RATIO_FROM_TRAIN: float = 0.15  # Training-only early-stopping subset (never from test)
SPLIT_RATIO_TOLERANCE: float = 1e-4

# Initial XGBoost baseline hyperparameters
DEFAULT_XGBOOST_PARAMS: Dict[str, object] = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": DEFAULT_RANDOM_SEED,
    "tree_method": "hist",
    "n_jobs": -1,
}

# Standard saved artifact paths
PREPROCESSING_PIPELINE_PATH: Path = SAVED_MODELS_DIR / "preprocessing_pipeline.joblib"
PREPROCESSING_METADATA_PATH: Path = MODEL_METADATA_DIR / "preprocessing_metadata.json"
PREPROCESSED_SPLITS_CACHE_PATH: Path = SAVED_MODELS_DIR / "preprocessed_splits.joblib"
IMPUTER_PATH: Path = PREPROCESSING_ARTIFACTS_DIR / "imputer.joblib"
SCALER_PATH: Path = PREPROCESSING_ARTIFACTS_DIR / "scaler.joblib"
FEATURE_NAMES_PATH: Path = PREPROCESSING_ARTIFACTS_DIR / "feature_names.json"
PREPROCESSING_META_PATH: Path = PREPROCESSING_ARTIFACTS_DIR / "preprocessing_metadata.json"
PATIENT_SPLITS_PATH: Path = MODEL_METADATA_DIR / "patient_splits.csv"
XGBOOST_MODEL_PATH: Path = SAVED_MODELS_DIR / "estra_xgboost_model.joblib"
XGBOOST_NATIVE_PATH: Path = SAVED_MODELS_DIR / "estra_xgboost_model.json"
MODEL_METADATA_PATH: Path = MODEL_METADATA_DIR / "model_metadata.json"
EVALUATION_METRICS_JSON: Path = METRICS_DIR / "evaluation_metrics.json"
EVALUATION_METRICS_CSV: Path = METRICS_DIR / "evaluation_metrics.csv"
MODEL_EVAL_REPORT_TXT: Path = REPORTS_DIR / "model_evaluation_report.txt"
CONFUSION_MATRIX_PNG: Path = FIGURES_DIR / "confusion_matrix.png"
ROC_CURVE_PNG: Path = FIGURES_DIR / "roc_curve.png"
PR_CURVE_PNG: Path = FIGURES_DIR / "precision_recall_curve.png"
FEATURE_IMPORTANCE_PNG: Path = FIGURES_DIR / "feature_importance.png"
ERRORS_LOG_PATH: Path = LOGS_DIR / "estra_errors.log"

# Preprocessing & Missing-Value Reports
INITIAL_MISSING_CSV: Path = REPORTS_DIR / "initial_missing_values.csv"
INITIAL_MISSING_XLSX: Path = REPORTS_DIR / "initial_missing_values.xlsx"
INITIAL_MISSING_PNG: Path = FIGURES_DIR / "initial_missing_values.png"
BEFORE_AFTER_MISSING_PNG: Path = FIGURES_DIR / "missing_values_before_after.png"
PREPROCESSING_REPORT_XLSX: Path = DATASET_REPORTS_DIR / "preprocessing_report.xlsx"
PREPROCESSING_REPORT_CSV: Path = DATASET_REPORTS_DIR / "preprocessing_report.csv"
PREPROCESSING_SUMMARY_TXT: Path = REPORTS_DIR / "preprocessing_summary.txt"

# Existing precomputed reports (used for fast startup verification when up to date)
EXISTING_DATASET_SUMMARY_CSV: Path = DATASET_REPORTS_DIR / "dataset_summary.csv"
EXISTING_PATIENT_SUMMARY_CSV: Path = DATASET_REPORTS_DIR / "patient_summary.csv"
EXISTING_CLINICAL_SUMMARY_CSV: Path = RESULTS_DIR / "clinical_variable_summary.csv"

# Canonical centralized model verification states
MODEL_STATUS_NOT_TRAINED: str = "MODEL NOT TRAINED"
MODEL_STATUS_SAVED: str = "MODEL SAVED"
MODEL_STATUS_VERIFIED: str = "MODEL VERIFIED"
MODEL_STATUS_UNAVAILABLE: str = "MODEL UNAVAILABLE"

# Application metadata & disclaimer
APP_NAME: str = "ESTra"
APP_VERSION: str = "v1.0.0"
APP_TITLE: str = "ESTra — Early Sepsis Detection Using Clinical Time-Series Data"
APP_SUBTITLE: str = "Clinical Intelligence Platform"
RESEARCH_DISCLAIMER: str = (
    "ESTra is an academic research prototype. Predictions are not medical diagnoses "
    "and must not be used as a substitute for professional clinical assessment."
)

# Futuristic Clinical Intelligence Light Palette
THEME_COLORS: Dict[str, str] = {
    "bg_main": "#F4F7FB",
    "bg_sidebar": "#FFFFFF",
    "bg_card": "#FFFFFF",
    "bg_card_alt": "#F8FAFC",
    "border": "#E2E8F0",
    "primary": "#2563EB",
    "primary_hover": "#1D4ED8",
    "secondary": "#3B82F6",
    "cyan": "#06B6D4",
    "light_blue": "#EFF6FF",
    "light_cyan": "#ECFEFF",
    "text_main": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#94A3B8",
    "success": "#16A34A",
    "warning": "#D97706",
    "danger": "#DC2626",
}


def ensure_app_directories() -> None:
    """Create all required application directories if missing (non-destructive)."""
    for directory in (
        PROCESSED_TRAIN_DIR,
        PROCESSED_TEST_DIR,
        SPLITS_TRAIN_A_DIR,
        SPLITS_TRAIN_B_DIR,
        SPLITS_TEST_A_DIR,
        SPLITS_TEST_B_DIR,
        SPLITS_METADATA_DIR,
        SAVED_MODELS_DIR,
        MODEL_METADATA_DIR,
        PREPROCESSING_ARTIFACTS_DIR,
        DATASET_REPORTS_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
        REPORTS_DIR,
        ICONS_DIR,
        IMAGES_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
