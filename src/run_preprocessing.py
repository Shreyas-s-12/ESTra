"""CLI runner to execute the complete Phase-I 40,336-patient preprocessing pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.preprocessing import run_preprocessing_pipeline
from config import DEFAULT_RANDOM_SEED, DEFAULT_SPLIT_RATIOS


def main() -> None:
    def _prog(pct: int, msg: str) -> None:
        print(f"[{pct:3d}%] {msg}", flush=True)

    meta = run_preprocessing_pipeline(
        dataset_scope="Combined (A + B)",
        max_patients=None,
        train_ratio=DEFAULT_SPLIT_RATIOS["train"],
        test_ratio=DEFAULT_SPLIT_RATIOS["test"],
        random_state=DEFAULT_RANDOM_SEED,
        imputation_strategy="patient_ffill_then_median",
        scaling_strategy="standard",
        include_missing_indicators=True,
        write_processed_csvs=True,
        export_split_folders=True,
        progress_cb=_prog,
    )
    print("\n=== PREPROCESSING EXECUTION COMPLETE ===", flush=True)
    print("Total patients:", meta["total_patients"])
    print("Total observations:", meta["total_observations"])
    print("Initial missing:", meta["initial_missing_cells"], f"({meta['initial_missing_pct']}%)")
    print("After ffill missing:", meta["after_ffill_missing_cells"], f"({meta['after_ffill_missing_pct']}%)")
    print("Verification:", meta["verification"])
    print("Validation summary:", meta["validation_summary"])
    print("Split summary:", meta["split_summary"])
    print("Elapsed:", meta["elapsed_seconds"], "sec")


if __name__ == "__main__":
    main()
