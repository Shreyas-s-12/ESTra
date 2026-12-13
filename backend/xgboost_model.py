"""XGBoost training, validation monitoring, cooperative stop, and model persistence."""

from __future__ import annotations

from datetime import datetime
import json
import threading
import time
from typing import Any, Callable, Dict, Optional

import joblib
import numpy as np
import xgboost as xgb

from backend.preprocessing import load_preprocessing_pipeline
from backend.utils import get_logger
from config import (
    DEFAULT_XGBOOST_PARAMS,
    MODEL_METADATA_PATH,
    PREPROCESSED_SPLITS_CACHE_PATH,
    XGBOOST_MODEL_PATH,
    XGBOOST_NATIVE_PATH,
    ensure_app_directories,
)

LOGGER = get_logger("ESTra.XGBoostModel")


class _QtProgressStopCallback(xgb.callback.TrainingCallback):
    """Stream XGBoost iteration progress to the UI and support cooperative cancellation."""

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
            pct = 10 + int(85 * (step / self.total_rounds))
            val_loss = ""
            if "validation_1" in evals_log and "logloss" in evals_log["validation_1"]:
                val_loss = f" | Val LogLoss: {evals_log['validation_1']['logloss'][-1]:.4f}"
            self.progress_cb(pct, f"Boosting round {step}/{self.total_rounds}{val_loss}")

        if self.stop_event is not None and self.stop_event.is_set():
            self.stopped_early = True
            LOGGER.info("Cooperative stop requested at boosting round %d.", step)
            return True
        return False


def train_xgboost_model(
    n_estimators: int = int(DEFAULT_XGBOOST_PARAMS["n_estimators"]),
    max_depth: int = int(DEFAULT_XGBOOST_PARAMS["max_depth"]),
    learning_rate: float = float(DEFAULT_XGBOOST_PARAMS["learning_rate"]),
    subsample: float = float(DEFAULT_XGBOOST_PARAMS["subsample"]),
    colsample_bytree: float = float(DEFAULT_XGBOOST_PARAMS["colsample_bytree"]),
    use_scale_pos_weight: bool = True,
    early_stopping_rounds: int = 30,
    random_state: int = int(DEFAULT_XGBOOST_PARAMS["random_state"]),
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Train XGBoost baseline on preprocessed train split, monitor on val split, leave test untouched."""
    ensure_app_directories()
    if not PREPROCESSED_SPLITS_CACHE_PATH.is_file():
        raise FileNotFoundError(
            "Preprocessed split data not found. Run Data Preprocessing first."
        )

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb(2, "Loading preprocessed train & validation splits...")

    bundle = joblib.load(PREPROCESSED_SPLITS_CACHE_PATH)
    _, prep_meta = load_preprocessing_pipeline()

    X_train: np.ndarray = bundle["X_train"]
    y_train: np.ndarray = bundle["y_train"]
    X_val: np.ndarray = bundle["X_val"]
    y_val: np.ndarray = bundle["y_val"]
    feature_names = list(bundle["feature_names"])

    n_pos_train = int((y_train == 1).sum())
    n_neg_train = int((y_train == 0).sum())
    n_pos_val = int((y_val == 1).sum())
    n_neg_val = int((y_val == 0).sum())

    if n_pos_train == 0 or n_neg_train == 0:
        raise ValueError("Training split must contain both positive and negative SepsisLabel samples.")

    scale_pos_weight = (n_neg_train / n_pos_train) if use_scale_pos_weight else 1.0

    cb = _QtProgressStopCallback(n_estimators, progress_cb=progress_cb, stop_event=stop_event)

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
    if early_stopping_rounds and early_stopping_rounds > 0:
        params["early_stopping_rounds"] = int(early_stopping_rounds)

    if progress_cb:
        progress_cb(8, f"Training XGBoost (scale_pos_weight={scale_pos_weight:.2f})...")

    model = xgb.XGBClassifier(**params, callbacks=[cb])
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )

    evals_res = model.evals_result()
    train_loss = evals_res.get("validation_0", {}).get("logloss", [])
    val_loss = evals_res.get("validation_1", {}).get("logloss", [])

    if progress_cb:
        progress_cb(96, "Saving trained XGBoost model & metadata...")

    # Save via Joblib AND native XGBoost JSON
    joblib.dump(model, XGBOOST_MODEL_PATH)
    model.save_model(XGBOOST_NATIVE_PATH)

    elapsed = round(time.perf_counter() - t0, 2)
    metadata: Dict[str, Any] = {
        "model_type": "XGBClassifier",
        "model_version": "1.0.0",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "training_duration_sec": elapsed,
        "stopped_by_user": cb.stopped_early,
        "num_boosted_rounds": int(model.get_booster().num_boosted_rounds()),
        "best_iteration": int(getattr(model, "best_iteration", model.get_booster().num_boosted_rounds() - 1)),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "hyperparameters": params,
        "train_observations": int(len(y_train)),
        "train_positive": n_pos_train,
        "train_negative": n_neg_train,
        "val_observations": int(len(y_val)),
        "val_positive": n_pos_val,
        "val_negative": n_neg_val,
        "preprocessing_config": {
            "dataset_scope": prep_meta.get("dataset_scope"),
            "imputation_strategy": prep_meta.get("imputation_strategy"),
            "scaling_strategy": prep_meta.get("scaling_strategy"),
            "include_missing_indicators": prep_meta.get("include_missing_indicators"),
            "split_ratios": prep_meta.get("split_ratios"),
            "split_summary": prep_meta.get("split_summary"),
        },
        "eval_history": {
            "train_logloss": [float(x) for x in train_loss],
            "val_logloss": [float(x) for x in val_loss],
        },
        "model_path": str(XGBOOST_MODEL_PATH),
    }

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    if progress_cb:
        progress_cb(100, "Model training complete and saved.")

    LOGGER.info(
        "XGBoost trained (%d rounds) in %.2fs | final val logloss=%.4f",
        metadata["num_boosted_rounds"],
        elapsed,
        val_loss[-1] if val_loss else float("nan"),
    )
    return metadata


def load_saved_xgboost_model() -> tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """Load saved XGBoost model and metadata."""
    if not XGBOOST_MODEL_PATH.is_file():
        raise FileNotFoundError(
            "No saved XGBoost model found. Train a model first on the Model Training page."
        )
    model: xgb.XGBClassifier = joblib.load(XGBOOST_MODEL_PATH)
    metadata: Dict[str, Any] = {}
    if MODEL_METADATA_PATH.is_file():
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)
    return model, metadata
