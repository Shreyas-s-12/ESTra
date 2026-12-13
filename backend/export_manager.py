"""Unified CSV, Excel, image, and summary report exports for ESTra."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from config import CLINICAL_COLUMNS, RESEARCH_DISCLAIMER, TARGET_COLUMN


def export_dataframe_csv(df: pd.DataFrame, output_path: Path) -> Path:
    """Export any DataFrame to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def export_single_patient_excel(
    df_patient: pd.DataFrame,
    output_path: Path,
    summary_info: Dict[str, Any] | None = None,
) -> Path:
    """Export a single selected patient's hourly record to a formatted Excel workbook."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()

    ws_info = wb.active
    ws_info.title = "Patient Summary"
    pid = str(df_patient["PatientID"].iloc[0]) if "PatientID" in df_patient.columns else output_path.stem
    ws_info["A1"] = f"ESTra Patient Record — {pid}"
    ws_info["A1"].font = Font(name="Calibri", size=14, bold=True, color="1F4E78")
    ws_info["A2"] = RESEARCH_DISCLAIMER
    ws_info["A2"].font = Font(name="Calibri", size=9, italic=True, color="595959")

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

    if summary_info is None:
        clin_miss = int(df_patient[CLINICAL_COLUMNS].isna().sum().sum())
        clin_tot = len(df_patient) * len(CLINICAL_COLUMNS)
        summary_info = {
            "Patient ID": pid,
            "Dataset": str(df_patient["Dataset"].iloc[0]) if "Dataset" in df_patient.columns else "N/A",
            "Total Observations": len(df_patient),
            "Missing Clinical Cells": f"{clin_miss} / {clin_tot} ({100.0 * clin_miss / clin_tot:.2f}%)" if clin_tot else "0",
            "SepsisLabel=1 Hours": int((df_patient[TARGET_COLUMN] == 1).sum()) if TARGET_COLUMN in df_patient.columns else "N/A",
        }

    ws_info.cell(row=4, column=1, value="Field").fill = header_fill
    ws_info.cell(row=4, column=1).font = header_font
    ws_info.cell(row=4, column=2, value="Value").fill = header_fill
    ws_info.cell(row=4, column=2).font = header_font

    for row_idx, (k, v) in enumerate(summary_info.items(), start=5):
        ws_info.cell(row=row_idx, column=1, value=str(k)).font = Font(name="Calibri", size=10, bold=True)
        ws_info.cell(row=row_idx, column=2, value=str(v)).font = Font(name="Calibri", size=10)
    ws_info.column_dimensions["A"].width = 28
    ws_info.column_dimensions["B"].width = 42

    ws_obs = wb.create_sheet(title="Hourly Observations")
    for c_idx, col_name in enumerate(df_patient.columns, start=1):
        cell = ws_obs.cell(row=1, column=c_idx, value=str(col_name))
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    sepsis_fill = PatternFill("solid", fgColor="FCE4D6")
    sep_col_idx = list(df_patient.columns).index(TARGET_COLUMN) if TARGET_COLUMN in df_patient.columns else None

    for r_idx, row in enumerate(df_patient.itertuples(index=False), start=2):
        is_sep = sep_col_idx is not None and row[sep_col_idx] == 1
        for c_idx, val in enumerate(row, start=1):
            clean = None if pd.isna(val) else val
            cell = ws_obs.cell(row=r_idx, column=c_idx, value=clean)
            cell.font = Font(name="Calibri", size=10)
            if is_sep:
                cell.fill = sepsis_fill

    ws_obs.freeze_panes = "A2"
    for c_idx, col_name in enumerate(df_patient.columns, start=1):
        ws_obs.column_dimensions[get_column_letter(c_idx)].width = max(len(str(col_name)) + 4, 11)

    wb.save(output_path)
    return output_path


def export_dataset_summary_report(overview: Dict[str, Any], output_path: Path) -> Path:
    """Export dataset overview metrics to CSV or Excel."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        ("Total Patients", overview.get("total_patients")),
        ("Training Set A Patients", overview.get("set_a_patients")),
        ("Training Set B Patients", overview.get("set_b_patients")),
        ("Total Clinical Variables", overview.get("total_clinical_variables")),
        ("Sepsis-Positive Patients", overview.get("sepsis_positive_patients")),
        ("Non-Sepsis Patients", overview.get("non_sepsis_patients")),
        ("Total Hourly Observations", overview.get("total_observations")),
        ("Sepsis-Positive Observations", overview.get("sepsis_positive_obs")),
        ("Non-Sepsis Observations", overview.get("non_sepsis_obs")),
        ("Mean Observations / Patient", overview.get("mean_obs")),
        ("Median Observations / Patient", overview.get("median_obs")),
        ("Min Observations / Patient", overview.get("min_obs")),
        ("Max Observations / Patient", overview.get("max_obs")),
    ]
    df = pd.DataFrame(rows, columns=["Metric", "Value"])
    if output_path.suffix.lower() == ".xlsx":
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Dataset Summary", index=False)
    else:
        df.to_csv(output_path, index=False)
    return output_path


def export_evaluation_excel(eval_result: Dict[str, Any], output_path: Path) -> Path:
    """Export test-set evaluation metrics, confusion matrix, and feature importance to Excel."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = eval_result["metrics"]
    cm = metrics["confusion_matrix"]
    fi_df: pd.DataFrame = eval_result["feature_importance_df"]

    metrics_rows = [
        {"Metric": k, "Value": v}
        for k, v in metrics.items()
        if k != "confusion_matrix"
    ]
    cm_df = pd.DataFrame(
        [
            {"Actual \\ Predicted": "Actual 0 (Non-Sepsis)", "Predicted 0": cm["tn"], "Predicted 1": cm["fp"]},
            {"Actual \\ Predicted": "Actual 1 (SepsisLabel=1)", "Predicted 0": cm["fn"], "Predicted 1": cm["tp"]},
        ]
    )

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        pd.DataFrame(metrics_rows).to_excel(writer, sheet_name="Evaluation Metrics", index=False)
        cm_df.to_excel(writer, sheet_name="Confusion Matrix", index=False)
        fi_df.to_excel(writer, sheet_name="Feature Importance", index=False)
    return output_path


def export_evaluation_report_md(
    eval_result: Dict[str, Any],
    model_meta: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate a readable Markdown model evaluation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m = eval_result["metrics"]
    cm = m["confusion_matrix"]
    fi_top = eval_result["feature_importance_df"].head(15)

    lines = [
        "# ESTra — XGBoost Model Evaluation Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Evaluation Split:** {m['evaluation_split']}  ",
        f"**Probability Threshold:** {m['threshold']:.2f}  ",
        "",
        f"> {RESEARCH_DISCLAIMER}",
        "",
        "## Test Set Performance Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Test Patients | {m['test_patients']:,} |",
        f"| Test Observations | {m['test_observations']:,} |",
        f"| Accuracy | {m['accuracy']:.4f} |",
        f"| Precision | {m['precision']:.4f} |",
        f"| Recall / Sensitivity | {m['recall_sensitivity']:.4f} |",
        f"| Specificity | {m['specificity']:.4f} |",
        f"| F1-Score | {m['f1_score']:.4f} |",
        f"| AUROC | {m['auroc']:.4f} |",
        f"| AUPRC | {m['auprc']:.4f} |",
        "",
        "## Confusion Matrix (Untouched Test Set)",
        "",
        f"- **True Negatives (TN):** {cm['tn']:,}",
        f"- **False Positives (FP):** {cm['fp']:,}",
        f"- **False Negatives (FN):** {cm['fn']:,}",
        f"- **True Positives (TP):** {cm['tp']:,}",
        "",
        "## Top 15 Features by Model-Specific Predictive Importance (Gain)",
        "*Note: Model-specific predictive importance does not imply clinical causation.*",
        "",
        "| Rank | Feature | Gain Importance |",
        "|---:|---|---:|",
    ]
    for i, row in fi_top.iterrows():
        lines.append(f"| {i + 1} | `{row['feature']}` | {row['importance_gain']:.4f} |")

    if model_meta:
        lines.extend(
            [
                "",
                "## Model & Preprocessing Configuration",
                f"- **Model:** {model_meta.get('model_type', 'XGBClassifier')} ({model_meta.get('num_boosted_rounds', '?')} trees)",
                f"- **Preprocessing:** {model_meta.get('preprocessing_config', {})}",
            ]
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
