"""End-to-end runner for ESTra comprehensive clinical variable analysis."""

from __future__ import annotations

import sys
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from clinical_analysis import (
    CLINICAL_EXCEL_PATH,
    CLINICAL_SUMMARY_CSV,
    MISSING_RANKING_CSV,
    SEPSIS_RANKING_CSV,
    analyze_clinical_variables,
    collect_dataset_arrays,
)


def main() -> None:
    from clinical_visualizations import generate_all_visualizations

    t0 = time.perf_counter()
    print("Loading 40,336 processed patient CSVs (patient-level & observation-level)...")
    data = collect_dataset_arrays(batch_size=500)

    print("Running statistical analysis, patient-level inference, and Excel/CSV export...")
    analysis_out = analyze_clinical_variables(data)

    print("Generating visualizations in results/figures/...")
    figures = generate_all_visualizations(analysis_out, data)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted comprehensive clinical variable analysis in {elapsed:.2f}s\n")

    print("=== TASK 1: DATASET OVERVIEW ===")
    print(analysis_out["overview_df"].to_string(index=False))

    print("\n=== TASK 3 & 5A: AVAILABILITY RANKING (ALL 40) ===")
    print(
        analysis_out["missing_ranking_df"][
            [
                "availability_rank",
                "variable",
                "category",
                "availability_tier",
                "availability_pct",
                "missing_pct",
                "set_a_availability_pct",
                "set_b_availability_pct",
            ]
        ].to_string(index=False)
    )

    print("\n=== TASK 4 & 5B: SEPSIS ASSOCIATION RANKING (ALL 40) ===")
    print(
        analysis_out["sepsis_ranking_df"][
            [
                "sepsis_association_rank",
                "variable",
                "category",
                "pat_sepsis_n",
                "pat_non_sepsis_n",
                "pat_sepsis_median",
                "pat_non_sepsis_median",
                "rank_biserial_r",
                "effect_size_tier",
                "mwu_p_fdr_bh",
                "paired_rank_biserial_r",
                "wilcoxon_p_fdr_bh",
            ]
        ].to_string(index=False)
    )

    print("\n=== TASK 5C: CLINICAL MONITORING PRIORITY COUNTS ===")
    print(
        analysis_out["summary_df"]
        .groupby("clinical_monitoring_priority")["variable"]
        .apply(list)
        .to_string()
    )

    print("\n=== GENERATED ARTIFACTS ===")
    for p in (
        CLINICAL_EXCEL_PATH,
        CLINICAL_SUMMARY_CSV,
        MISSING_RANKING_CSV,
        SEPSIS_RANKING_CSV,
        *figures,
    ):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
