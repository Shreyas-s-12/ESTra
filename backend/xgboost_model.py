"""XGBoost training, internal training-only early-stopping, cooperative stop, and safe persistence."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import pickle
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb

from backend.preprocessing import load_preprocessing_pipeline
from backend.utils import get_logger
from config import (
    DEFAULT_XGBOOST_PARAMS,
    ERRORS_LOG_PATH,
    FEATURE_NAMES_PATH,
    IMPUTER_PATH,
    INTERNAL_VAL_RATIO_FROM_TRAIN,
    MODEL_METADATA_PATH,
    MODEL_STATUS_NOT_TRAINED,
    MODEL_STATUS_SAVED,
    MODEL_STATUS_UNAVAILABLE,
    MODEL_STATUS_VERIFIED,
    PREPROCESSED_SPLITS_CACHE_PATH,
    PREPROCESSING_META_PATH,
    PREPROCESSING_PIPELINE_PATH,
    SCALER_PATH,
    XGBOOST_MODEL_PATH,
    XGBOOST_NATIVE_PATH,
    ensure_app_directories,
)

LOGGER = get_logger("ESTra.XGBoostModel")


class _ProgressStopCallback(xgb.callback.TrainingCallback):
    """Stream iteration progress during fit(). Never persisted with the final model."""

    def __init__(
        self,
        total_rounds: int,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self.total_rounds = max(1, total_rounds)
        self.progress_cb = progress_cb
        self.stop_event = stop_event
        self.stopped_early = False

    def after_iteration(self, model: xgb.Booster, epoch: int, evals_log: Dict[str, Any]) -> bool:
        step = epoch + 1
        if self.progress_cb and (step % 5 == 0 or step == self.total_rounds):
            pct = 10 + int(82 * (step / self.total_rounds))
            loss_txt = ""
            if "validation_1" in evals_log and "logloss" in evals_log["validation_1"]:
                loss_txt = f" | Internal-Val LogLoss: {evals_log['validation_1']['logloss'][-1]:.4f}"
            elif "validation_0" in evals_log and "logloss" in evals_log["validation_0"]:
                loss_txt = f" | Train LogLoss: {evals_log['validation_0']['logloss'][-1]:.4f}"
            self.progress_cb(pct, f"Boosting round {step}/{self.total_rounds}{loss_txt}")

        if self.stop_event is not None and self.stop_event.is_set():
            self.stopped_early = True
            LOGGER.info("Cooperative stop requested at boosting round %d.", step)
            return True
        return False


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def save_xgboost_model(model: xgb.XGBClassifier, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Strip non-serializable callbacks, save XGBoost model + metadata atomically, and verify reload."""
    ensure_app_directories()

    # CRITICAL FIX: Never serialize PyQt QThread / WorkerThread bound callbacks inside XGBClassifier
    model.set_params(callbacks=None)
    if hasattr(model, "callbacks"):
        model.callbacks = None

    # Verify in-memory picklability BEFORE writing to disk
    pickle.dumps(model)

    # Save native XGBoost JSON format atomically (keep .json extension so XGBoost chooses JSON, not UBJSON)
    tmp_native = XGBOOST_NATIVE_PATH.with_name(f"tmp_{XGBOOST_NATIVE_PATH.name}")
    model.save_model(tmp_native)
    os.replace(tmp_native, XGBOOST_NATIVE_PATH)

    # Save Joblib bundle atomically (so failed serialization can never leave a 2-byte corrupt file)
    tmp_joblib = XGBOOST_MODEL_PATH.with_suffix(".joblib.tmp")
    joblib.dump(model, tmp_joblib)
    os.replace(tmp_joblib, XGBOOST_MODEL_PATH)

    # Verify immediate reload from disk before claiming saved/verified
    reloaded_model = xgb.XGBClassifier()
    reloaded_model.load_model(XGBOOST_NATIVE_PATH)
    _ = reloaded_model.get_booster().num_boosted_rounds()
    _ = joblib.load(XGBOOST_MODEL_PATH).get_booster()

    metadata["verified_reload"] = True
    _atomic_write_json(MODEL_METADATA_PATH, metadata)
    return metadata


def train_xgboost_model(
    dataset_scope: str = "Combined (A + B)",
    n_estimators: int = int(DEFAULT_XGBOOST_PARAMS["n_estimators"]),
    max_depth: int = int(DEFAULT_XGBOOST_PARAMS["max_depth"]),
    learning_rate: float = float(DEFAULT_XGBOOST_PARAMS["learning_rate"]),
    subsample: float = float(DEFAULT_XGBOOST_PARAMS["subsample"]),
    colsample_bytree: float = float(DEFAULT_XGBOOST_PARAMS["colsample_bytree"]),
    use_scale_pos_weight: bool = True,
    early_stopping_rounds: int = 30,
    classification_threshold: float = 0.50,
    random_state: int = int(DEFAULT_XGBOOST_PARAMS["random_state"]),
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Train XGBoost baseline strictly on the 70% Training patients; keep 30% Test set untouched."""
    ensure_app_directories()
    if not PREPROCESSED_SPLITS_CACHE_PATH.is_file():
        raise FileNotFoundError(
            "Preprocessed split cache not found. Run 70:30 Preprocessing first."
        )

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb(2, f"Loading 70:30 preprocessed training split ({dataset_scope})...")

    bundle = joblib.load(PREPROCESSED_SPLITS_CACHE_PATH)
    _, prep_meta = load_preprocessing_pipeline()

    X_train_all: np.ndarray = bundle["X_train"]
    y_train_all: np.ndarray = bundle["y_train"]
    meta_train_all: pd.DataFrame = bundle["meta_train"].reset_index(drop=True)
    meta_test_all: pd.DataFrame = bundle["meta_test"].reset_index(drop=True)
    feature_names = list(bundle["feature_names"])

    if dataset_scope in ("Training Set A", "Training Set B"):
        tr_mask = (meta_train_all["Dataset"] == dataset_scope).to_numpy()
        te_mask = (meta_test_all["Dataset"] == dataset_scope).to_numpy()
        X_train = X_train_all[tr_mask]
        y_train = y_train_all[tr_mask]
        meta_train = meta_train_all.loc[tr_mask].reset_index(drop=True)
        meta_test_scope = meta_test_all.loc[te_mask]
        sources_list = [dataset_scope]
    else:
        X_train = X_train_all
        y_train = y_train_all
        meta_train = meta_train_all
        meta_test_scope = meta_test_all
        sources_list = ["Training Set A", "Training Set B"]

    if len(y_train) == 0:
        raise ValueError(f"No training observations available for dataset scope '{dataset_scope}'.")

    train_patients = int(meta_train["PatientID"].nunique())
    test_patients = int(meta_test_scope["PatientID"].nunique())

    # Optional internal validation carved STRICTLY from Training patients for early stopping
    use_internal_es = bool(early_stopping_rounds and early_stopping_rounds > 0 and train_patients >= 10)
    if use_internal_es:
        pat_stats = (
            pd.DataFrame({"PatientID": meta_train["PatientID"], "y": y_train})
            .groupby("PatientID", as_index=False)["y"]
            .max()
        )
        vc = pat_stats["y"].value_counts()
        strat = pat_stats["y"] if (len(vc) >= 2 and int(vc.min()) >= 2) else None
        fit_pids_df, val_pids_df = train_test_split(
            pat_stats,
            test_size=INTERNAL_VAL_RATIO_FROM_TRAIN,
            stratify=strat,
            random_state=int(random_state),
        )
        fit_set = set(fit_pids_df["PatientID"])
        is_fit = meta_train["PatientID"].isin(fit_set).to_numpy()
        X_fit, y_fit = X_train[is_fit], y_train[is_fit]
        X_val_int, y_val_int = X_train[~is_fit], y_train[~is_fit]
        eval_set = [(X_fit, y_fit), (X_val_int, y_val_int)]
    else:
        X_fit, y_fit = X_train, y_train
        X_val_int, y_val_int = np.empty((0, X_train.shape[1]), dtype=X_train.dtype), np.empty(0, dtype=y_train.dtype)
        eval_set = [(X_fit, y_fit)]

    n_pos_fit = int((y_fit == 1).sum())
    n_neg_fit = int((y_fit == 0).sum())
    n_pos_total_train = int((y_train == 1).sum())
    n_neg_total_train = int((y_train == 0).sum())

    if n_pos_fit == 0 or n_neg_fit == 0:
        raise ValueError("Training subset must contain both positive and negative SepsisLabel samples.")

    scale_pos_weight = (n_neg_fit / n_pos_fit) if use_scale_pos_weight else 1.0

    cb = _ProgressStopCallback(n_estimators, progress_cb=progress_cb, stop_event=stop_event)

    params: Dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "scale_pos_weight": float(scale_pos_weight),
        "eval_metric": "logloss",
        "random_state": int(random_state),
        "tree_method": "hist",
        "n_jobs": -1,
    }
    if use_internal_es:
        params["early_stopping_rounds"] = int(early_stopping_rounds)

    if progress_cb:
        progress_cb(
            8,
            f"Training XGBoost ({dataset_scope}, {train_patients:,} train pts, scale_pos_weight={scale_pos_weight:.2f})...",
        )

    model = xgb.XGBClassifier(**params, callbacks=[cb])
    model.fit(X_fit, y_fit, eval_set=eval_set, verbose=False)

    evals_res = model.evals_result()
    train_loss = evals_res.get("validation_0", {}).get("logloss", [])
    val_loss = evals_res.get("validation_1", {}).get("logloss", [])

    if progress_cb:
        progress_cb(95, "Saving XGBoost model (native JSON + Joblib) & verifying reload...")

    elapsed = round(time.perf_counter() - t0, 2)
    num_rounds = int(model.get_booster().num_boosted_rounds())

    metadata: Dict[str, Any] = {
        "model_name": "ESTra Phase-I XGBoost Baseline",
        "algorithm": "XGBClassifier (hist)",
        "model_type": "XGBClassifier",
        "model_version": "1.0.0",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "training_duration_sec": elapsed,
        "stopped_by_user": cb.stopped_early,
        "dataset_scope": dataset_scope,
        "dataset_sources": sources_list,
        "split_ratio": "70/30",
        "random_state": int(random_state),
        "classification_threshold": float(classification_threshold),
        "num_boosted_rounds": num_rounds,
        "best_iteration": int(getattr(model, "best_iteration", max(0, num_rounds - 1))),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "hyperparameters": params,
        "train_patients": train_patients,
        "test_patients": test_patients,
        "train_observations": int(len(y_train)),
        "train_positive": n_pos_total_train,
        "train_negative": n_neg_total_train,
        "fit_observations": int(len(y_fit)),
        "internal_val_observations": int(len(y_val_int)),
        "internal_val_positive": int((y_val_int == 1).sum()),
        "internal_val_negative": int((y_val_int == 0).sum()),
        "preprocessing_artifacts": {
            "pipeline_path": str(PREPROCESSING_PIPELINE_PATH),
            "imputer_path": str(IMPUTER_PATH),
            "scaler_path": str(SCALER_PATH),
            "feature_names_path": str(FEATURE_NAMES_PATH),
            "preprocessing_metadata_path": str(PREPROCESSING_META_PATH),
        },
        "preprocessing_config": {
            "dataset_scope": prep_meta.get("dataset_scope"),
            "imputation_strategy": prep_meta.get("imputation_strategy"),
            "scaling_strategy": prep_meta.get("scaling_strategy"),
            "include_missing_indicators": prep_meta.get("include_missing_indicators"),
            "split_ratios": prep_meta.get("split_ratios"),
        },
        "eval_history": {
            "train_logloss": [float(x) for x in train_loss],
            "val_logloss": [float(x) for x in val_loss],
        },
        "native_model_path": str(XGBOOST_NATIVE_PATH),
        "model_path": str(XGBOOST_MODEL_PATH),
    }

    metadata = save_xgboost_model(model, metadata)

    if progress_cb:
        progress_cb(100, "Model trained, saved atomically, and verified from disk.")

    LOGGER.info(
        "XGBoost trained (%s, %d rounds) in %.2fs | saved=%s",
        dataset_scope,
        num_rounds,
        elapsed,
        XGBOOST_NATIVE_PATH,
    )
    return metadata


def _write_error_diagnostic(line: str) -> None:
    """Append diagnostic trace line directly to logs/estra_errors.log."""
    ensure_app_directories()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(ERRORS_LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(f"{ts} [DIAGNOSTIC] {line}\n")


def load_saved_xgboost_model() -> tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """Load saved XGBoost model (native JSON preferred, Joblib fallback) and metadata."""
    has_native = XGBOOST_NATIVE_PATH.is_file() and XGBOOST_NATIVE_PATH.stat().st_size > 100
    has_joblib = XGBOOST_MODEL_PATH.is_file() and XGBOOST_MODEL_PATH.stat().st_size > 100

    if not has_native and not has_joblib:
        raise FileNotFoundError(
            f"Model file not found at {XGBOOST_NATIVE_PATH} or {XGBOOST_MODEL_PATH}. "
            "Train and save the XGBoost model first."
        )

    model: Optional[xgb.XGBClassifier] = None
    loaded_path: Optional[Path] = None
    last_err: Optional[Exception] = None

    if has_native:
        try:
            m = xgb.XGBClassifier()
            m.load_model(XGBOOST_NATIVE_PATH)
            _ = m.get_booster().num_boosted_rounds()
            model = m
            loaded_path = XGBOOST_NATIVE_PATH
        except Exception as exc:  # noqa: BLE001
            last_err = exc

    if model is None and has_joblib:
        try:
            m = joblib.load(XGBOOST_MODEL_PATH)
            _ = m.get_booster().num_boosted_rounds()
            model = m
            loaded_path = XGBOOST_MODEL_PATH
        except Exception as exc:  # noqa: BLE001
            last_err = exc

    if model is None:
        raise RuntimeError(
            f"Saved XGBoost model at {XGBOOST_NATIVE_PATH} / {XGBOOST_MODEL_PATH} could not be loaded ({last_err})."
        )

    if not MODEL_METADATA_PATH.is_file():
        raise FileNotFoundError(f"Model metadata file missing: {MODEL_METADATA_PATH}")

    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    metadata["_loaded_model_path"] = str(loaded_path)
    return model, metadata


def load_verified_model(diagnostic_log: bool = False) -> Dict[str, Any]:
    """Single authoritative loader resolving and verifying XGBoost model + metadata + preprocessing artifacts."""
    diagnostics: List[str] = []

    def _diag(msg: str) -> None:
        diagnostics.append(msg)
        if diagnostic_log:
            _write_error_diagnostic(msg)

    try:
        native_exists = XGBOOST_NATIVE_PATH.is_file()
        joblib_exists = XGBOOST_MODEL_PATH.is_file()
        _diag(
            f"Model path checked: native={XGBOOST_NATIVE_PATH} (exists={native_exists}), "
            f"joblib={XGBOOST_MODEL_PATH} (exists={joblib_exists})"
        )
        if not native_exists and not joblib_exists:
            raise FileNotFoundError(
                f"Saved model file not found (expected {XGBOOST_NATIVE_PATH} or {XGBOOST_MODEL_PATH})."
            )

        # 1 & 2. Load XGBoost model & metadata
        model, model_meta = load_saved_xgboost_model()
        loaded_path = model_meta.get("_loaded_model_path", str(XGBOOST_NATIVE_PATH))
        n_trees = int(model.get_booster().num_boosted_rounds())
        _diag(f"Model loaded successfully from {loaded_path} ({n_trees} trees)")
        _diag(
            f"Metadata loaded from {MODEL_METADATA_PATH}: "
            f"feature_count={model_meta.get('feature_count')}, scope={model_meta.get('dataset_scope')}"
        )

        # 3. Load preprocessing metadata & feature schema
        if not PREPROCESSING_META_PATH.is_file():
            raise FileNotFoundError(f"Preprocessing metadata missing: {PREPROCESSING_META_PATH}")
        with open(PREPROCESSING_META_PATH, "r", encoding="utf-8") as fh:
            prep_meta = json.load(fh)

        if not FEATURE_NAMES_PATH.is_file():
            raise FileNotFoundError(f"Feature schema file missing: {FEATURE_NAMES_PATH}")
        with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as fh:
            feat_info = json.load(fh)
        schema_features: List[str] = list(feat_info.get("feature_names", []))
        clinical_cols: List[str] = list(feat_info.get("clinical_columns", []))

        # 4. Load imputer
        imp_strategy = str(prep_meta.get("imputation_strategy", "patient_ffill_then_median"))
        if imp_strategy != "none":
            if not IMPUTER_PATH.is_file():
                raise FileNotFoundError(f"Saved imputer missing: {IMPUTER_PATH}")
            imputer = joblib.load(IMPUTER_PATH)
            _diag(f"Imputer loaded successfully from {IMPUTER_PATH} ({type(imputer).__name__})")
        else:
            imputer = joblib.load(IMPUTER_PATH) if IMPUTER_PATH.is_file() else None
            _diag(f"Imputer optional/none (strategy={imp_strategy})")

        # 5. Load scaler
        sc_strategy = str(prep_meta.get("scaling_strategy", "standard"))
        if sc_strategy != "none":
            if not SCALER_PATH.is_file():
                raise FileNotFoundError(f"Saved scaler missing: {SCALER_PATH}")
            scaler = joblib.load(SCALER_PATH)
            _diag(f"Scaler loaded successfully from {SCALER_PATH} ({type(scaler).__name__})")
        else:
            scaler = joblib.load(SCALER_PATH) if SCALER_PATH.is_file() else None
            _diag(f"Scaler optional/none (strategy={sc_strategy})")

        # 6. Load EstraPreprocessor bundle
        if not PREPROCESSING_PIPELINE_PATH.is_file():
            raise FileNotFoundError(f"Saved preprocessing pipeline missing: {PREPROCESSING_PIPELINE_PATH}")
        pipeline, _ = load_preprocessing_pipeline()
        if not getattr(pipeline, "is_fitted", False):
            raise RuntimeError(f"Preprocessing pipeline at {PREPROCESSING_PIPELINE_PATH} is not fitted.")

        # 7. Validate feature schema & exact ordering across artifacts + XGBoost booster
        model_features: List[str] = list(model_meta.get("feature_names", []))
        if not model_features:
            raise ValueError(f"Model metadata at {MODEL_METADATA_PATH} has empty feature_names.")
        if schema_features != model_features:
            raise ValueError(
                f"Feature schema mismatch: {FEATURE_NAMES_PATH} has {len(schema_features)} features "
                f"vs {MODEL_METADATA_PATH} has {len(model_features)} features."
            )
        if list(pipeline.feature_names) != model_features:
            raise ValueError(
                f"Preprocessing pipeline feature mismatch: {PREPROCESSING_PIPELINE_PATH} vs {MODEL_METADATA_PATH}."
            )

        booster_feats = int(model.get_booster().num_features())
        if booster_feats != len(model_features):
            raise ValueError(
                f"XGBoost booster feature count ({booster_feats}) != metadata feature count ({len(model_features)})."
            )

        _diag(
            f"Feature schema validated cleanly: {len(model_features)} ordered features match model, "
            "preprocessing pipeline, and feature_names.json."
        )
        return {
            "model": model,
            "model_path": loaded_path,
            "model_metadata": model_meta,
            "imputer": imputer,
            "scaler": scaler,
            "preprocessor": pipeline,
            "feature_names": model_features,
            "clinical_columns": clinical_cols,
            "preprocessing_metadata": prep_meta,
            "diagnostics": diagnostics,
        }
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        LOGGER.error("load_verified_model failed: %s\n%s", exc, tb)
        _diag(f"Verification FAILED: {exc}")
        raise


def get_centralized_model_status() -> Dict[str, Any]:
    """Authoritative model state check shared across header, training, evaluation, and prediction."""
    has_any_model = (
        (XGBOOST_NATIVE_PATH.is_file() and XGBOOST_NATIVE_PATH.stat().st_size > 0)
        or (XGBOOST_MODEL_PATH.is_file() and XGBOOST_MODEL_PATH.stat().st_size > 0)
    )
    if not has_any_model:
        return {
            "status": MODEL_STATUS_NOT_TRAINED,
            "verified": False,
            "badge_kind": "warning",
            "header_text": MODEL_STATUS_NOT_TRAINED,
            "detail": f"No saved model file found at {XGBOOST_NATIVE_PATH} or {XGBOOST_MODEL_PATH}.",
            "model_metadata": {},
            "diagnostics": [],
        }

    try:
        bundle = load_verified_model(diagnostic_log=False)
        meta = bundle["model_metadata"]
        trees = meta.get("num_boosted_rounds", "?")
        return {
            "status": MODEL_STATUS_VERIFIED,
            "verified": True,
            "badge_kind": "success",
            "header_text": f"{MODEL_STATUS_VERIFIED} ({trees} trees)",
            "detail": f"Verified model ({bundle['model_path']}) + imputer + scaler + {len(bundle['feature_names'])} features.",
            "model_metadata": meta,
            "diagnostics": bundle["diagnostics"],
        }
    except FileNotFoundError as exc:
        # Model exists on disk, or metadata/preprocessing dependency is missing
        model_loads = False
        meta: Dict[str, Any] = {}
        try:
            _, meta = load_saved_xgboost_model()
            model_loads = True
        except Exception:  # noqa: BLE001
            model_loads = False
        return {
            "status": MODEL_STATUS_SAVED if model_loads else MODEL_STATUS_UNAVAILABLE,
            "verified": False,
            "badge_kind": "warning" if model_loads else "danger",
            "header_text": MODEL_STATUS_SAVED if model_loads else MODEL_STATUS_UNAVAILABLE,
            "detail": str(exc),
            "model_metadata": meta,
            "diagnostics": [str(exc)],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": MODEL_STATUS_UNAVAILABLE,
            "verified": False,
            "badge_kind": "danger",
            "header_text": MODEL_STATUS_UNAVAILABLE,
            "detail": str(exc),
            "model_metadata": {},
            "diagnostics": [str(exc)],
        }
