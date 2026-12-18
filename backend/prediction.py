"""Patient-level hourly early sepsis probability prediction using centralized verified model loader."""

from __future__ import annotations

from datetime import datetime
import traceback
from typing import Any, Dict

import numpy as np
import pandas as pd

from backend.data_loader import load_patient_df
from backend.preprocessing import validate_dataset
from backend.utils import get_logger
from backend.xgboost_model import load_verified_model
from config import ERRORS_LOG_PATH, PREDICTIONS_DIR, TARGET_COLUMN, ensure_app_directories

LOGGER = get_logger("ESTra.Prediction")


def _diag_log(msg: str) -> None:
    ensure_app_directories()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(ERRORS_LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(f"{ts} [PREDICTION] {msg}\n")


def predict_for_patient(
    dataset_name: str,
    patient_id: str,
    threshold: float = 0.50,
    save_csv: bool = False,
) -> Dict[str, Any]:
    """Run hourly inference on a patient record using the centralized verified model + preprocessing bundle."""
    try:
        verified = load_verified_model(diagnostic_log=True)
        model = verified["model"]
        model_meta = verified["model_metadata"]
        preprocessor = verified["preprocessor"]
        prep_meta = verified["preprocessing_metadata"]
        expected_features = verified["feature_names"]

        df_patient = load_patient_df(dataset_name, patient_id, include_metadata=True)
        if any(str(c).endswith("_isna") for c in df_patient.columns):
            raise ValueError(
                f"Patient '{patient_id}' DataFrame already contains preprocessed '_isna' columns; "
                "refusing double-preprocessing during inference."
            )
        validate_dataset(df_patient)
        _diag_log(
            f"Patient loaded (raw unscaled observations): id={df_patient['PatientID'].iloc[0]}, "
            f"dataset={dataset_name}, observations={len(df_patient)}, "
            f"raw_missing_cells={int(df_patient.iloc[:, 3:-1].isna().sum().sum()) if len(df_patient.columns) > 4 else 'n/a'}"
        )

        # Apply exact training-time preprocessing without fitting anything new
        X_patient, y_actual, _ = preprocessor.transform(df_patient)

        # Enforce exact feature ordering matching saved model metadata
        if list(preprocessor.feature_names) != expected_features:
            idx_map = [preprocessor.feature_names.index(f) for f in expected_features]
            X_patient = X_patient[:, idx_map]

        if np.isnan(X_patient).any() or np.isinf(X_patient).any():
            raise ValueError("Preprocessed patient matrix contains unresolved NaN or infinite values.")

        proba_mat = model.predict_proba(X_patient)
        classes = np.asarray(getattr(model, "classes_", [0, 1]))
        pos_matches = np.where(classes == 1)[0]
        if len(pos_matches) == 0:
            raise ValueError(f"Trained classifier classes {classes.tolist()} do not contain positive class 1.")
        pos_col = int(pos_matches[0])
        probs = proba_mat[:, pos_col]
        if np.isnan(probs).any() or np.isinf(probs).any():
            raise ValueError("Model returned non-finite prediction probabilities.")
        preds = (probs >= float(threshold)).astype(int)

        _diag_log(
            f"Prediction succeeded for {df_patient['PatientID'].iloc[0]}: "
            f"rows={len(probs)}, max_prob={float(np.max(probs)):.4f}, mean_prob={float(np.mean(probs)):.4f}"
        )

        pred_df = pd.DataFrame(
            {
                "PatientID": df_patient["PatientID"],
                "Dataset": df_patient["Dataset"],
                "Hour": df_patient["Hour"],
                "ICULOS": df_patient["ICULOS"],
                "PredictedProbability": np.round(probs, 4),
                "PredictedClass": preds,
                "PredictionCategory": np.where(
                    preds == 1,
                    "Higher Predicted Probability",
                    "Lower Predicted Probability",
                ),
            }
        )

        if y_actual is not None:
            pred_df["ActualSepsisLabel"] = y_actual.to_numpy(dtype=int)

        saved_path = None
        if save_csv:
            ensure_app_directories()
            clean_id = str(df_patient["PatientID"].iloc[0])
            saved_path = PREDICTIONS_DIR / f"{clean_id}_predictions.csv"
            pred_df.to_csv(saved_path, index=False)

        return {
            "patient_id": str(df_patient["PatientID"].iloc[0]),
            "dataset": dataset_name,
            "threshold": float(threshold),
            "patient_df": df_patient,
            "predictions_df": pred_df,
            "max_probability": float(np.max(probs)),
            "mean_probability": float(np.mean(probs)),
            "positive_hours_predicted": int((preds == 1).sum()),
            "actual_sepsis_hours": int((df_patient[TARGET_COLUMN] == 1).sum())
            if TARGET_COLUMN in df_patient.columns
            else None,
            "model_trained_at": model_meta.get("trained_at", "Unknown"),
            "imputation_strategy": prep_meta.get("imputation_strategy", "Unknown"),
            "model_path": verified["model_path"],
            "saved_csv_path": saved_path,
        }
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        LOGGER.error("Prediction failed for %s (%s): %s\n%s", patient_id, dataset_name, exc, tb)
        _diag_log(f"Prediction FAILED for {patient_id} ({dataset_name}): {exc}\n{tb}")
        raise
