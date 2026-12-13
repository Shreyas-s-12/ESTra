"""Dataset analysis, CSV report generation, and Excel workbook builder for ESTra."""

from __future__ import annotations

from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from config import (
    ALL_COLUMNS,
    CLINICAL_COLUMNS,
    CONVERSION_REPORT_CSV,
    DATASET_SUMMARY_CSV,
    EXCEL_REPORT_PATH,
    MISSING_VALUES_CSV,
    PATIENT_SUMMARY_CSV,
    SPLIT_CONFIG,
    TARGET_COLUMN,
)

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
SUBHEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
SUBHEADER_FONT = Font(name="Calibri", size=11, bold=True, color="1F4E78")
TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1F4E78")
NOTE_FONT = Font(name="Calibri", size=10, italic=True, color="595959")
BODY_FONT = Font(name="Calibri", size=10, color="000000")
ZEBRA_FILL = PatternFill("solid", fgColor="F9FAFC")
THIN_BORDER = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)


def _compute_array_stats(arr: np.ndarray, total_rows: int, missing_count: int) -> dict[str, Any]:
    """Compute exact summary statistics for a 1D non-null numpy array."""
    valid_count = int(arr.size)
    missing_pct = round(100.0 * missing_count / total_rows, 4) if total_rows > 0 else 0.0
    if valid_count == 0:
        return {
            "total_rows": total_rows,
            "valid_count": 0,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "min": np.nan,
            "q25": np.nan,
            "median": np.nan,
            "mean": np.nan,
            "q75": np.nan,
            "max": np.nan,
            "std": np.nan,
        }
    q25, median, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "total_rows": total_rows,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "missing_pct": missing_pct,
        "min": float(np.min(arr)),
        "q25": float(q25),
        "median": float(median),
        "mean": float(np.mean(arr)),
        "q75": float(q75),
        "max": float(np.max(arr)),
        "std": float(np.std(arr, ddof=1)) if valid_count > 1 else 0.0,
    }


def build_variable_summaries(
    split_total_rows: dict[str, int],
    split_missing: dict[str, dict[str, int]],
    split_non_null: dict[str, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build Overall and per-split variable statistics and missing-value DataFrames."""
    split_frames: dict[str, pd.DataFrame] = {}
    for split_name in SPLIT_CONFIG:
        rows = []
        tot = split_total_rows[split_name]
        for col in ALL_COLUMNS:
            stats = _compute_array_stats(
                split_non_null[split_name][col],
                tot,
                split_missing[split_name][col],
            )
            rows.append(
                {
                    "variable": col,
                    "role": "Target" if col == TARGET_COLUMN else "Clinical",
                    **stats,
                }
            )
        split_frames[split_name] = pd.DataFrame(rows)

    overall_rows = []
    overall_total_rows = sum(split_total_rows.values())
    for col in ALL_COLUMNS:
        merged_arr = np.concatenate(
            [split_non_null[split][col] for split in SPLIT_CONFIG]
        )
        overall_missing = sum(split_missing[split][col] for split in SPLIT_CONFIG)
        stats = _compute_array_stats(merged_arr, overall_total_rows, overall_missing)
        overall_rows.append(
            {
                "variable": col,
                "role": "Target" if col == TARGET_COLUMN else "Clinical",
                **stats,
            }
        )
    overall_df = pd.DataFrame(overall_rows)
    return overall_df, split_frames


def build_dataset_summary_df(
    patient_df: pd.DataFrame,
    split_total_rows: dict[str, int],
    split_missing: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Compute high-level dataset summary across Training Set A, Training Set B, and Overall."""
    records = []
    scopes = list(SPLIT_CONFIG.keys()) + ["Overall"]
    for scope in scopes:
        if scope == "Overall":
            sub = patient_df
            total_obs = sum(split_total_rows.values())
            clin_missing = sum(
                split_missing[s][col] for s in SPLIT_CONFIG for col in CLINICAL_COLUMNS
            )
        else:
            sub = patient_df[patient_df["dataset"] == scope]
            total_obs = split_total_rows[scope]
            clin_missing = sum(split_missing[scope][col] for col in CLINICAL_COLUMNS)

        total_patients = len(sub)
        sepsis_patients = int((sub["sepsis_positive"] == 1).sum())
        non_sepsis_patients = int((sub["sepsis_positive"] == 0).sum())
        sepsis_pos_obs = int(sub["sepsis_pos_obs"].sum())
        sepsis_neg_obs = int(sub["sepsis_neg_obs"].sum())
        total_clin_cells = total_obs * len(CLINICAL_COLUMNS)

        records.append(
            {
                "dataset": scope,
                "total_patients": total_patients,
                "total_observations": total_obs,
                "clinical_variables": len(CLINICAL_COLUMNS),
                "total_columns": len(ALL_COLUMNS),
                "sepsis_positive_patients": sepsis_patients,
                "sepsis_positive_patient_pct": round(
                    100.0 * sepsis_patients / total_patients, 4
                ),
                "non_sepsis_patients": non_sepsis_patients,
                "non_sepsis_patient_pct": round(
                    100.0 * non_sepsis_patients / total_patients, 4
                ),
                "sepsis_positive_observations": sepsis_pos_obs,
                "sepsis_positive_obs_pct": round(100.0 * sepsis_pos_obs / total_obs, 4),
                "sepsis_negative_observations": sepsis_neg_obs,
                "sepsis_negative_obs_pct": round(100.0 * sepsis_neg_obs / total_obs, 4),
                "mean_obs_per_patient": round(float(sub["observations"].mean()), 2),
                "median_obs_per_patient": float(sub["observations"].median()),
                "min_obs_per_patient": int(sub["observations"].min()),
                "max_obs_per_patient": int(sub["observations"].max()),
                "clinical_missing_cells": clin_missing,
                "clinical_total_cells": total_clin_cells,
                "overall_clinical_missing_pct": round(
                    100.0 * clin_missing / total_clin_cells, 4
                ),
            }
        )
    return pd.DataFrame(records)


def build_missing_values_df(
    overall_df: pd.DataFrame, split_frames: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Create combined missing-value comparison table across Overall, Set A, and Set B."""
    set_a = split_frames["Training Set A"].set_index("variable")
    set_b = split_frames["Training Set B"].set_index("variable")
    ov = overall_df.set_index("variable")

    rows = []
    for var in ALL_COLUMNS:
        rows.append(
            {
                "variable": var,
                "role": ov.loc[var, "role"],
                "overall_total_obs": int(ov.loc[var, "total_rows"]),
                "overall_valid_count": int(ov.loc[var, "valid_count"]),
                "overall_missing_count": int(ov.loc[var, "missing_count"]),
                "overall_missing_pct": float(ov.loc[var, "missing_pct"]),
                "set_a_valid_count": int(set_a.loc[var, "valid_count"]),
                "set_a_missing_count": int(set_a.loc[var, "missing_count"]),
                "set_a_missing_pct": float(set_a.loc[var, "missing_pct"]),
                "set_b_valid_count": int(set_b.loc[var, "valid_count"]),
                "set_b_missing_count": int(set_b.loc[var, "missing_count"]),
                "set_b_missing_pct": float(set_b.loc[var, "missing_pct"]),
            }
        )
    return pd.DataFrame(rows)


def _write_dataframe_table(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    df: pd.DataFrame,
    start_row: int,
    start_col: int = 1,
    integer_cols: set[str] | None = None,
    pct_cols: set[str] | None = None,
) -> int:
    """Write a styled DataFrame table to an openpyxl worksheet and return next free row."""
    integer_cols = integer_cols or set()
    pct_cols = pct_cols or set()

    for col_idx, col_name in enumerate(df.columns, start=start_col):
        cell = ws.cell(row=start_row, column=col_idx, value=str(col_name))
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws.row_dimensions[start_row].height = 24

    for r_offset, row in enumerate(df.itertuples(index=False), start=1):
        r_idx = start_row + r_offset
        for c_offset, (col_name, val) in enumerate(zip(df.columns, row)):
            c_idx = start_col + c_offset
            clean_val = None if (isinstance(val, float) and np.isnan(val)) else val
            cell = ws.cell(row=r_idx, column=c_idx, value=clean_val)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            if r_offset % 2 == 0:
                cell.fill = ZEBRA_FILL
            if col_name in integer_cols and isinstance(clean_val, (int, float)):
                cell.number_format = "#,##0"
            elif col_name in pct_cols and isinstance(clean_val, (int, float)):
                cell.number_format = "0.00"
            elif isinstance(clean_val, float):
                cell.number_format = "#,##0.0000"

    return start_row + len(df) + 2


def _autofit_columns(ws: openpyxl.worksheet.worksheet.Worksheet, max_width: int = 38) -> None:
    """Auto-fit column widths with reasonable padding and ceiling."""
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            if cell.row <= 2:
                continue
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), max_width)


def _add_sheet_title(
    ws: openpyxl.worksheet.worksheet.Worksheet, title: str, subtitle: str
) -> int:
    """Add a styled title and subtitle at the top of a worksheet."""
    ws["A1"] = title
    ws["A1"].font = TITLE_FONT
    ws["A2"] = subtitle
    ws["A2"].font = NOTE_FONT
    return 4


def _build_split_summary_sheet(
    wb: openpyxl.Workbook,
    sheet_title: str,
    split_summary_row: pd.Series,
    var_df: pd.DataFrame,
) -> None:
    """Create Training Set A or B Summary worksheet."""
    ws = wb.create_sheet(title=sheet_title)
    row_ptr = _add_sheet_title(
        ws,
        f"ESTra — {sheet_title}",
        "Summary KPIs and per-variable descriptive statistics (raw un-imputed observations).",
    )

    kpi_df = pd.DataFrame(
        [
            ("Total Patients", int(split_summary_row["total_patients"])),
            ("Total Hourly Observations", int(split_summary_row["total_observations"])),
            ("Clinical Variables", int(split_summary_row["clinical_variables"])),
            ("Total Columns (incl. SepsisLabel)", int(split_summary_row["total_columns"])),
            ("Sepsis-Positive Patients", int(split_summary_row["sepsis_positive_patients"])),
            ("Sepsis-Positive Patient (%)", float(split_summary_row["sepsis_positive_patient_pct"])),
            ("Non-Sepsis Patients", int(split_summary_row["non_sepsis_patients"])),
            ("Non-Sepsis Patient (%)", float(split_summary_row["non_sepsis_patient_pct"])),
            ("Sepsis-Positive Observations", int(split_summary_row["sepsis_positive_observations"])),
            ("Sepsis-Positive Observation (%)", float(split_summary_row["sepsis_positive_obs_pct"])),
            ("Sepsis-Negative Observations", int(split_summary_row["sepsis_negative_observations"])),
            ("Sepsis-Negative Observation (%)", float(split_summary_row["sepsis_negative_obs_pct"])),
            ("Mean Hours / Patient", float(split_summary_row["mean_obs_per_patient"])),
            ("Median Hours / Patient", float(split_summary_row["median_obs_per_patient"])),
            ("Overall Clinical Missing (%)", float(split_summary_row["overall_clinical_missing_pct"])),
        ],
        columns=["Metric", "Value"],
    )
    row_ptr = _write_dataframe_table(ws, kpi_df, row_ptr)

    ws.cell(row=row_ptr, column=1, value="Variable Statistics").font = SUBHEADER_FONT
    row_ptr += 1
    _write_dataframe_table(
        ws,
        var_df,
        row_ptr,
        integer_cols={"total_rows", "valid_count", "missing_count"},
        pct_cols={"missing_pct"},
    )
    _autofit_columns(ws)


def generate_reports(results: dict[str, Any]) -> dict[str, Any]:
    """Generate all CSV reports and the 7-sheet Excel workbook."""
    conversion_df: pd.DataFrame = results["conversion_df"]
    patient_df: pd.DataFrame = results["patient_df"]
    split_total_rows: dict[str, int] = results["split_total_rows"]
    split_missing: dict[str, dict[str, int]] = results["split_missing"]
    split_non_null: dict[str, dict[str, np.ndarray]] = results["split_non_null"]

    overall_var_df, split_var_frames = build_variable_summaries(
        split_total_rows, split_missing, split_non_null
    )
    dataset_summary_df = build_dataset_summary_df(
        patient_df, split_total_rows, split_missing
    )
    missing_values_df = build_missing_values_df(overall_var_df, split_var_frames)

    # 1. Write the 4 required CSV reports
    dataset_summary_df.to_csv(DATASET_SUMMARY_CSV, index=False)
    missing_values_df.to_csv(MISSING_VALUES_CSV, index=False)
    patient_df.to_csv(PATIENT_SUMMARY_CSV, index=False)
    conversion_df.to_csv(CONVERSION_REPORT_CSV, index=False)

    # 2. Build the 7-sheet Excel workbook
    wb = openpyxl.Workbook()

    # Sheet 1: Dataset Overview
    ws1 = wb.active
    ws1.title = "Dataset Overview"
    r = _add_sheet_title(
        ws1,
        "ESTra — PhysioNet 2019 Sepsis Dataset Overview",
        "Primary format: individual CSVs under dataset/processed/. No imputation, normalization, or split merging performed.",
    )
    overview_transposed = dataset_summary_df.set_index("dataset").T.reset_index()
    overview_transposed.columns = ["Metric", "Training Set A", "Training Set B", "Overall"]
    r = _write_dataframe_table(ws1, overview_transposed, r)

    # Validation Snapshot on Overview
    total_files = len(conversion_df)
    success_files = int((conversion_df["status"] == "SUCCESS").sum())
    failed_files = int((conversion_df["status"] != "SUCCESS").sum())
    ws1.cell(row=r, column=1, value="Conversion & Validation Snapshot").font = SUBHEADER_FONT
    r += 1
    val_snap = pd.DataFrame(
        [
            ("Total Raw PSV Files", sum(results["raw_file_counts"].values())),
            ("Total Converted CSV Files", sum(results["csv_file_counts"].values())),
            ("Successful Validations", success_files),
            ("Failed Validations", failed_files),
            ("Conversion Success Rate (%)", round(100.0 * success_files / total_files, 4)),
            ("Processing Time (seconds)", round(results["elapsed_seconds"], 2)),
        ],
        columns=["Validation Check", "Result"],
    )
    _write_dataframe_table(ws1, val_snap, r)
    _autofit_columns(ws1)

    # Sheet 2 & 3: Training Set A Summary & Training Set B Summary
    summary_by_scope = dataset_summary_df.set_index("dataset")
    _build_split_summary_sheet(
        wb,
        "Training Set A Summary",
        summary_by_scope.loc["Training Set A"],
        split_var_frames["Training Set A"],
    )
    _build_split_summary_sheet(
        wb,
        "Training Set B Summary",
        summary_by_scope.loc["Training Set B"],
        split_var_frames["Training Set B"],
    )

    # Sheet 4: Patient Summary (Aggregate stats + curated 30-patient sample, NOT all 40,336 records)
    ws4 = wb.create_sheet(title="Patient Summary")
    r = _add_sheet_title(
        ws4,
        "ESTra — Patient Cohort Summary",
        "Cohort-level patient distributions plus a 30-patient sample. Full 40,336-patient table is in dataset/reports/patient_summary.csv.",
    )
    cohort_rows = []
    for scope_name, grp in [
        ("Overall", patient_df),
        ("Training Set A", patient_df[patient_df["dataset"] == "Training Set A"]),
        ("Training Set B", patient_df[patient_df["dataset"] == "Training Set B"]),
        ("Sepsis-Positive (Overall)", patient_df[patient_df["sepsis_positive"] == 1]),
        ("Non-Sepsis (Overall)", patient_df[patient_df["sepsis_positive"] == 0]),
    ]:
        cohort_rows.append(
            {
                "cohort": scope_name,
                "patient_count": len(grp),
                "mean_age": round(float(grp["age"].mean()), 2),
                "median_age": round(float(grp["age"].median()), 2),
                "male_pct": round(100.0 * float((grp["gender"] == 1).mean()), 2),
                "female_pct": round(100.0 * float((grp["gender"] == 0).mean()), 2),
                "min_hours": int(grp["observations"].min()),
                "p25_hours": float(grp["observations"].quantile(0.25)),
                "median_hours": float(grp["observations"].median()),
                "mean_hours": round(float(grp["observations"].mean()), 2),
                "p75_hours": float(grp["observations"].quantile(0.75)),
                "max_hours": int(grp["observations"].max()),
                "mean_missing_pct": round(float(grp["clinical_missing_pct"].mean()), 2),
            }
        )
    cohort_df = pd.DataFrame(cohort_rows)
    r = _write_dataframe_table(
        ws4,
        cohort_df,
        r,
        integer_cols={"patient_count", "min_hours", "max_hours"},
        pct_cols={"male_pct", "female_pct", "mean_missing_pct"},
    )

    ws4.cell(
        row=r,
        column=1,
        value="Representative Sample (30 Patients across Set A & Set B, Sepsis & Non-Sepsis)",
    ).font = SUBHEADER_FONT
    r += 1
    sample_parts = []
    for ds in ("Training Set A", "Training Set B"):
        for sep_flag in (1, 0):
            sub = patient_df[
                (patient_df["dataset"] == ds) & (patient_df["sepsis_positive"] == sep_flag)
            ]
            take = 7 if sep_flag == 1 else 8
            sample_parts.append(sub.head(take))
    sample_patients_df = pd.concat(sample_parts, ignore_index=True)
    _write_dataframe_table(
        ws4,
        sample_patients_df,
        r,
        integer_cols={
            "observations",
            "sepsis_positive",
            "sepsis_pos_obs",
            "sepsis_neg_obs",
            "clinical_missing_cells",
            "clinical_total_cells",
        },
        pct_cols={"clinical_missing_pct"},
    )
    _autofit_columns(ws4)

    # Sheet 5: Missing Value Analysis
    ws5 = wb.create_sheet(title="Missing Value Analysis")
    r = _add_sheet_title(
        ws5,
        "ESTra — Missing Value Analysis",
        "Missing value counts and percentages across all 40 clinical variables and SepsisLabel, sorted by overall missingness.",
    )
    missing_sorted = missing_values_df.sort_values(
        ["overall_missing_pct", "variable"], ascending=[False, True], ignore_index=True
    )
    _write_dataframe_table(
        ws5,
        missing_sorted,
        r,
        integer_cols={
            "overall_total_obs",
            "overall_valid_count",
            "overall_missing_count",
            "set_a_valid_count",
            "set_a_missing_count",
            "set_b_valid_count",
            "set_b_missing_count",
        },
        pct_cols={"overall_missing_pct", "set_a_missing_pct", "set_b_missing_pct"},
    )
    _autofit_columns(ws5)

    # Sheet 6: Clinical Variable Summary
    ws6 = wb.create_sheet(title="Clinical Variable Summary")
    r = _add_sheet_title(
        ws6,
        "ESTra — Clinical Variable Summary (Overall Dataset)",
        "Exact min, quartiles, median, mean, max, and standard deviation computed over non-missing raw values.",
    )
    set_a_idx = split_var_frames["Training Set A"].set_index("variable")
    set_b_idx = split_var_frames["Training Set B"].set_index("variable")
    clin_df = overall_var_df[overall_var_df["role"] == "Clinical"].copy()
    clin_df["set_a_mean"] = clin_df["variable"].map(set_a_idx["mean"])
    clin_df["set_a_median"] = clin_df["variable"].map(set_a_idx["median"])
    clin_df["set_b_mean"] = clin_df["variable"].map(set_b_idx["mean"])
    clin_df["set_b_median"] = clin_df["variable"].map(set_b_idx["median"])
    _write_dataframe_table(
        ws6,
        clin_df,
        r,
        integer_cols={"total_rows", "valid_count", "missing_count"},
        pct_cols={"missing_pct"},
    )
    _autofit_columns(ws6)

    # Sheet 7: Conversion Report (Summary + Validation checks + Failed list / Sample)
    ws7 = wb.create_sheet(title="Conversion Report")
    r = _add_sheet_title(
        ws7,
        "ESTra — PSV-to-CSV Conversion & Validation Report",
        "Audit summary across all 40,336 files. Full per-file audit log is stored in dataset/reports/conversion_report.csv.",
    )
    audit_rows = []
    for split_name in SPLIT_CONFIG:
        sub_c = conversion_df[conversion_df["dataset"] == split_name]
        raw_cnt = results["raw_file_counts"][split_name]
        csv_cnt = results["csv_file_counts"][split_name]
        ids_match = results["raw_patient_ids"][split_name] == results["csv_patient_ids"][split_name]
        audit_rows.append(
            {
                "dataset": split_name,
                "raw_psv_files": raw_cnt,
                "converted_csv_files": csv_cnt,
                "patient_ids_match": ids_match,
                "row_count_matches": int((sub_c["psv_rows"] == sub_c["csv_rows"]).sum()),
                "col_count_matches": int((sub_c["psv_cols"] == sub_c["csv_cols"]).sum()),
                "col_names_matches": int(sub_c["columns_match"].sum()),
                "sepsis_label_matches": int(sub_c["sepsis_label_match"].sum()),
                "missing_mask_matches": int(sub_c["missing_values_match"].sum()),
                "values_matches": int(sub_c["values_match"].sum()),
                "successful_conversions": int((sub_c["status"] == "SUCCESS").sum()),
                "failed_conversions": int((sub_c["status"] != "SUCCESS").sum()),
            }
        )
    audit_rows.append(
        {
            "dataset": "Overall",
            "raw_psv_files": sum(x["raw_psv_files"] for x in audit_rows),
            "converted_csv_files": sum(x["converted_csv_files"] for x in audit_rows),
            "patient_ids_match": all(x["patient_ids_match"] for x in audit_rows),
            "row_count_matches": sum(x["row_count_matches"] for x in audit_rows),
            "col_count_matches": sum(x["col_count_matches"] for x in audit_rows),
            "col_names_matches": sum(x["col_names_matches"] for x in audit_rows),
            "sepsis_label_matches": sum(x["sepsis_label_matches"] for x in audit_rows),
            "missing_mask_matches": sum(x["missing_mask_matches"] for x in audit_rows),
            "values_matches": sum(x["values_matches"] for x in audit_rows),
            "successful_conversions": sum(x["successful_conversions"] for x in audit_rows),
            "failed_conversions": sum(x["failed_conversions"] for x in audit_rows),
        }
    )
    audit_df = pd.DataFrame(audit_rows)
    r = _write_dataframe_table(
        ws7,
        audit_df,
        r,
        integer_cols={
            "raw_psv_files",
            "converted_csv_files",
            "row_count_matches",
            "col_count_matches",
            "col_names_matches",
            "sepsis_label_matches",
            "missing_mask_matches",
            "values_matches",
            "successful_conversions",
            "failed_conversions",
        },
    )

    failed_df = conversion_df[conversion_df["status"] != "SUCCESS"]
    if failed_df.empty:
        ws7.cell(
            row=r,
            column=1,
            value="Failed Conversions: None (0 failed files across all 40,336 patient files).",
        ).font = SUBHEADER_FONT
        r += 2
    else:
        ws7.cell(row=r, column=1, value="Failed Conversions").font = SUBHEADER_FONT
        r += 1
        r = _write_dataframe_table(ws7, failed_df, r)

    ws7.cell(
        row=r,
        column=1,
        value="Sample Verified File Records (First 10 from Set A & First 10 from Set B)",
    ).font = SUBHEADER_FONT
    r += 1
    sample_conv = pd.concat(
        [
            conversion_df[conversion_df["dataset"] == "Training Set A"].head(10),
            conversion_df[conversion_df["dataset"] == "Training Set B"].head(10),
        ],
        ignore_index=True,
    )
    _write_dataframe_table(
        ws7,
        sample_conv,
        r,
        integer_cols={"psv_rows", "csv_rows", "psv_cols", "csv_cols"},
    )
    _autofit_columns(ws7)

    wb.save(EXCEL_REPORT_PATH)

    return {
        "dataset_summary_df": dataset_summary_df,
        "missing_values_df": missing_values_df,
        "overall_var_df": overall_var_df,
        "audit_df": audit_df,
    }
