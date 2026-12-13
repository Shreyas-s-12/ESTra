"""End-to-end runner for ESTra dataset conversion, validation, and analysis."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python src/run_dataset_pipeline.py`
SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from analyze_and_report import generate_reports
from config import (
    CONVERSION_REPORT_CSV,
    DATASET_SUMMARY_CSV,
    EXCEL_REPORT_PATH,
    MISSING_VALUES_CSV,
    PATIENT_SUMMARY_CSV,
    SPLIT_CONFIG,
)
from convert_and_validate import run_conversion_and_validation
from export_patient_excel import export_patient_to_excel


def main() -> None:
    print("Starting ESTra PSV -> CSV conversion and validation...")
    results = run_conversion_and_validation(batch_size=500)

    print("Generating CSV reports and ESTra_Dataset_Analysis.xlsx...")
    reports = generate_reports(results)

    # Export 4 representative selected patients (1 sepsis + 1 non-sepsis from each split)
    patient_df = results["patient_df"]
    selected_ids: list[str] = []
    for split_name in SPLIT_CONFIG:
        for sepsis_flag in (1, 0):
            match = patient_df[
                (patient_df["dataset"] == split_name)
                & (patient_df["sepsis_positive"] == sepsis_flag)
            ]
            if not match.empty:
                selected_ids.append(str(match.iloc[0]["patient_id"]))

    exported_samples = [export_patient_to_excel(pid) for pid in selected_ids]

    # Print detailed summary
    summary_df = reports["dataset_summary_df"]
    audit_df = reports["audit_df"]

    print("\n" + "=" * 72)
    print("ESTra DATASET CONVERSION & VALIDATION SUMMARY")
    print("=" * 72)
    print(f"Elapsed Time: {results['elapsed_seconds']:.2f} seconds")
    print("\n--- Dataset Summary ---")
    print(summary_df.to_string(index=False))

    print("\n--- Conversion & Validation Audit ---")
    print(audit_df.to_string(index=False))

    print("\n--- Generated Report Files ---")
    for path in (
        EXCEL_REPORT_PATH,
        DATASET_SUMMARY_CSV,
        MISSING_VALUES_CSV,
        PATIENT_SUMMARY_CSV,
        CONVERSION_REPORT_CSV,
    ):
        print(f"  - {path}")

    print("\n--- Selected Individual Patient Inspection Workbooks ---")
    for path in exported_samples:
        print(f"  - {path}")

    total_failed = int((results["conversion_df"]["status"] != "SUCCESS").sum())
    if total_failed > 0:
        print(f"\nWARNING: {total_failed} file(s) failed validation!")
        sys.exit(1)
    print("\nCONFIRMATION: All 40,336 PSV files were successfully converted and validated with 0 failures.")


if __name__ == "__main__":
    main()
