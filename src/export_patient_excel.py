"""On-demand utility to export individual patient CSV records to formatted Excel workbooks."""

from __future__ import annotations

import argparse
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from config import CLINICAL_COLUMNS, PROCESSED_DIR, REPORTS_DIR, SPLIT_CONFIG, TARGET_COLUMN


def find_patient_csv(patient_id: str) -> tuple[str, Path]:
    """Locate a patient's processed CSV file across Training Set A and Training Set B."""
    clean_id = patient_id.removesuffix(".csv").removesuffix(".psv")
    for split_name, cfg in SPLIT_CONFIG.items():
        candidate = PROCESSED_DIR / cfg["processed_folder"] / f"{clean_id}.csv"
        if candidate.is_file():
            return split_name, candidate
    raise FileNotFoundError(
        f"Patient '{clean_id}' not found in processed Training Set A or B."
    )


def export_patient_to_excel(
    patient_id: str, output_dir: Path | None = None
) -> Path:
    """Export a single patient's hourly CSV observations to an inspection Excel workbook."""
    split_name, csv_path = find_patient_csv(patient_id)
    df = pd.read_csv(csv_path)

    target_dir = output_dir or (REPORTS_DIR / "selected_patients")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{csv_path.stem}.xlsx"

    wb = openpyxl.Workbook()

    # Sheet 1: Patient Overview
    ws_info = wb.active
    ws_info.title = "Patient Overview"
    ws_info["A1"] = f"ESTra Patient Inspection — {csv_path.stem}"
    ws_info["A1"].font = Font(name="Calibri", size=14, bold=True, color="1F4E78")

    sepsis_pos_obs = int((df[TARGET_COLUMN] == 1).sum())
    first_sepsis_hour = (
        float(df.loc[df[TARGET_COLUMN] == 1, "ICULOS"].iloc[0])
        if sepsis_pos_obs > 0
        else None
    )
    clin_missing = int(df[CLINICAL_COLUMNS].isna().sum().sum())
    clin_total = len(df) * len(CLINICAL_COLUMNS)

    summary_rows = [
        ("Patient ID", csv_path.stem),
        ("Dataset Split", split_name),
        ("Source CSV", str(csv_path)),
        ("Total Hourly Observations", len(df)),
        ("Sepsis-Positive Patient", "Yes" if sepsis_pos_obs > 0 else "No"),
        ("Sepsis-Positive Hours", sepsis_pos_obs),
        ("First SepsisLabel=1 ICULOS", first_sepsis_hour if first_sepsis_hour is not None else "N/A"),
        ("Age", float(df["Age"].dropna().iloc[0]) if df["Age"].notna().any() else None),
        ("Gender (0=F, 1=M)", float(df["Gender"].dropna().iloc[0]) if df["Gender"].notna().any() else None),
        ("Clinical Missing Cells", f"{clin_missing} / {clin_total} ({100.0 * clin_missing / clin_total:.2f}%)"),
    ]
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

    ws_info.cell(row=3, column=1, value="Field").fill = header_fill
    ws_info.cell(row=3, column=1).font = header_font
    ws_info.cell(row=3, column=2, value="Value").fill = header_fill
    ws_info.cell(row=3, column=2).font = header_font
    for idx, (k, v) in enumerate(summary_rows, start=4):
        ws_info.cell(row=idx, column=1, value=k).font = Font(name="Calibri", size=10, bold=True)
        ws_info.cell(row=idx, column=2, value=v).font = Font(name="Calibri", size=10)
    ws_info.column_dimensions["A"].width = 28
    ws_info.column_dimensions["B"].width = 48

    # Sheet 2: Hourly Observations
    ws_obs = wb.create_sheet(title="Hourly Observations")
    for c_idx, col_name in enumerate(df.columns, start=1):
        cell = ws_obs.cell(row=1, column=c_idx, value=col_name)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    sepsis_fill = PatternFill("solid", fgColor="FCE4D6")
    for r_idx, row in enumerate(df.itertuples(index=False), start=2):
        is_sepsis_row = row[-1] == 1
        for c_idx, val in enumerate(row, start=1):
            clean_val = None if pd.isna(val) else val
            cell = ws_obs.cell(row=r_idx, column=c_idx, value=clean_val)
            cell.font = Font(name="Calibri", size=10)
            if is_sepsis_row:
                cell.fill = sepsis_fill

    ws_obs.freeze_panes = "A2"
    for c_idx, col_name in enumerate(df.columns, start=1):
        ws_obs.column_dimensions[get_column_letter(c_idx)].width = max(len(col_name) + 4, 10)

    wb.save(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export selected ESTra patient CSV files to individual Excel workbooks."
    )
    parser.add_argument(
        "patient_ids",
        nargs="+",
        help="One or more patient IDs (e.g., p000001 p100001).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (defaults to dataset/reports/selected_patients).",
    )
    args = parser.parse_args()

    for pid in args.patient_ids:
        out_path = export_patient_to_excel(pid, args.output_dir)
        print(f"Exported {pid} -> {out_path}")


if __name__ == "__main__":
    main()
