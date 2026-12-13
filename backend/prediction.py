"""Patient-level hourly early sepsis probability prediction using saved artifacts."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from backend.data_loader import load_patient_df
from backend.preprocessing import load_preprocessing_pipeline
from backend.utils import get_logger
from backend.xgboost_model import load_saved_xgboost_model
from config import PREDICTIONS_DIR, TARGET_COLUMN, ensure_app_directories

LOGGER = get_logger("ESTra.Prediction")


def predict_for_patient(
    dataset_name: str,
    patient_id: str,
    threshold: float = 0.50,
    save_csv: bool = False,
) -> Dict[str, Any]:
    """Run hourly inference on a patient record using saved preprocessing and XGBoost model."""
    df_patient = load_patient_df(dataset_name, patient_id, include_metadata=True)
    preprocessor, prep_meta = load_preprocessing_pipeline()
    model, model_meta = load_saved_xgboost_model()

    X_patient, y_actual, _ = preprocessor.transform(df_patient)
    if X_patient.shape[1] != len(model_meta.get("feature_names", preprocessor.feature_names)):
        raise ValueError(
            "Feature mismatch between saved preprocessing pipeline and saved XGBoost model."
        )

    probs = model.predict_proba(X_patient)[:, 1]
    preds = (probs >= float(threshold)).astype(int)

    pred_df = pd.DataFrame(
        {
            "PatientID": df_patient["PatientID"],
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
        "saved_csv_path": saved_path,
    }
