"""Comprehensive clinical variable analysis, patient-level inference, and Excel/CSV reporting."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from clinical_metadata import (
    CAT_DEMO_ICU,
    CAT_LABS,
    CAT_VITALS,
    PRIORITY_HIGH,
    PRIORITY_LOWER,
    PRIORITY_MEDIUM,
    VARIABLE_METADATA,
    classify_availability_tier,
)
from config import (
    BASE_DIR,
    CLINICAL_COLUMNS,
    PROCESSED_DIR,
    RESULTS_DIR,
    SPLIT_CONFIG,
    TARGET_COLUMN,
)

FIGURES_DIR = RESULTS_DIR / "figures"
CLINICAL_EXCEL_PATH = RESULTS_DIR / "ESTra_Clinical_Variable_Analysis.xlsx"
CLINICAL_SUMMARY_CSV = RESULTS_DIR / "clinical_variable_summary.csv"
MISSING_RANKING_CSV = RESULTS_DIR / "missing_value_ranking.csv"
SEPSIS_RANKING_CSV = RESULTS_DIR / "sepsis_association_ranking.csv"

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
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


def _chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _process_csv_batch(args: tuple[str, list[str]]) -> dict[str, Any]:
    """Read a batch of processed patient CSVs and extract obs-level & patient-level summaries."""
    split_name, csv_paths = args
    n_files = len(csv_paths)
    n_cols = len(CLINICAL_COLUMNS)

    # Patient-level matrices: (n_files, n_cols) initialized to NaN
    pat_overall_mean = np.full((n_files, n_cols), np.nan, dtype=np.float64)
    pat_sepsis_mean = np.full((n_files, n_cols), np.nan, dtype=np.float64)
    pat_pre_sepsis_mean = np.full((n_files, n_cols), np.nan, dtype=np.float64)
    pat_non_sepsis_mean = np.full((n_files, n_cols), np.nan, dtype=np.float64)

    pat_is_sepsis = np.zeros(n_files, dtype=np.int8)
    pat_obs_counts = np.zeros(n_files, dtype=np.int32)
    pat_sepsis_obs_counts = np.zeros(n_files, dtype=np.int32)
    pat_non_sepsis_obs_counts = np.zeros(n_files, dtype=np.int32)
    pat_ids: list[str] = []

    obs_sepsis_chunks: list[list[np.ndarray]] = [[] for _ in range(n_cols)]
    obs_non_sepsis_chunks: list[list[np.ndarray]] = [[] for _ in range(n_cols)]
    split_missing = np.zeros(n_cols, dtype=np.int64)
    split_total_obs = 0

    for i, path_str in enumerate(csv_paths):
        path = Path(path_str)
        pat_ids.append(path.stem)
        df = pd.read_csv(path)
        n_rows = len(df)
        split_total_obs += n_rows
        pat_obs_counts[i] = n_rows

        y = df[TARGET_COLUMN].to_numpy(dtype=np.int8)
        sep_mask = y == 1
        non_mask = y == 0
        n_sep = int(sep_mask.sum())
        n_non = int(non_mask.sum())
        pat_sepsis_obs_counts[i] = n_sep
        pat_non_sepsis_obs_counts[i] = n_non
        is_sep_pat = 1 if n_sep > 0 else 0
        pat_is_sepsis[i] = is_sep_pat

        X = df[CLINICAL_COLUMNS].to_numpy(dtype=np.float64)
        nan_mask = np.isnan(X)
        split_missing += nan_mask.sum(axis=0)

        for c in range(n_cols):
            col_vals = X[:, c]
            valid_all = ~nan_mask[:, c]
            if valid_all.any():
                pat_overall_mean[i, c] = float(np.mean(col_vals[valid_all]))

            if is_sep_pat:
                valid_sep = valid_all & sep_mask
                if valid_sep.any():
                    vals_sep = col_vals[valid_sep]
                    obs_sepsis_chunks[c].append(vals_sep)
                    pat_sepsis_mean[i, c] = float(np.mean(vals_sep))
                valid_pre = valid_all & non_mask
                if valid_pre.any():
                    vals_pre = col_vals[valid_pre]
                    obs_non_sepsis_chunks[c].append(vals_pre)
                    pat_pre_sepsis_mean[i, c] = float(np.mean(vals_pre))
            else:
                if valid_all.any():
                    vals_non = col_vals[valid_all]
                    obs_non_sepsis_chunks[c].append(vals_non)
                    pat_non_sepsis_mean[i, c] = float(np.mean(vals_non))

    compact_obs_sep = [
        np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
        for chunks in obs_sepsis_chunks
    ]
    compact_obs_non = [
        np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
        for chunks in obs_non_sepsis_chunks
    ]

    return {
        "split_name": split_name,
        "pat_ids": pat_ids,
        "pat_is_sepsis": pat_is_sepsis,
        "pat_obs_counts": pat_obs_counts,
        "pat_sepsis_obs_counts": pat_sepsis_obs_counts,
        "pat_non_sepsis_obs_counts": pat_non_sepsis_obs_counts,
        "pat_overall_mean": pat_overall_mean,
        "pat_sepsis_mean": pat_sepsis_mean,
        "pat_pre_sepsis_mean": pat_pre_sepsis_mean,
        "pat_non_sepsis_mean": pat_non_sepsis_mean,
        "split_missing": split_missing,
        "split_total_obs": split_total_obs,
        "obs_sep": compact_obs_sep,
        "obs_non": compact_obs_non,
    }


def _describe_1d(arr: np.ndarray) -> dict[str, float]:
    """Return n, mean, median, std, q25, q75, iqr for a 1D non-null array."""
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "sd": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "iqr": np.nan,
        }
    q25, median, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "median": float(median),
        "sd": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute pooled standardized mean difference (a - b) / SD_pooled."""
    if a.size < 2 or b.size < 2:
        return float("nan")
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_sd = np.sqrt(((a.size - 1) * var_a + (b.size - 1) * var_b) / (a.size + b.size - 2))
    if pooled_sd == 0.0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_sd)


def _effect_tier(abs_r: float) -> str:
    """Romano et al. magnitude benchmarks for Cliff's delta / rank-biserial correlation."""
    if np.isnan(abs_r):
        return "N/A"
    if abs_r >= 0.474:
        return "Large (>=0.474)"
    if abs_r >= 0.330:
        return "Medium (0.330-0.473)"
    if abs_r >= 0.147:
        return "Small (0.147-0.329)"
    return "Negligible (<0.147)"


def _paired_wilcoxon_with_rb(
    post_vals: np.ndarray, pre_vals: np.ndarray
) -> tuple[int, float, float, float]:
    """Run two-sided Wilcoxon signed-rank test and compute matched-pairs rank-biserial r."""
    from scipy import stats

    diffs = post_vals - pre_vals
    nonzero = diffs != 0.0
    d_nz = diffs[nonzero]
    n_eff = int(d_nz.size)
    if n_eff < 10:
        return int(diffs.size), float("nan"), float("nan"), float("nan")

    res = stats.wilcoxon(post_vals, pre_vals, alternative="two-sided", zero_method="wilcox")
    ranks = stats.rankdata(np.abs(d_nz))
    w_pos = float(np.sum(ranks[d_nz > 0]))
    w_neg = float(np.sum(ranks[d_nz < 0]))
    total_w = w_pos + w_neg
    r_rb = (w_pos - w_neg) / total_w if total_w > 0 else 0.0
    return int(diffs.size), float(res.statistic), float(res.pvalue), float(r_rb)


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        val = (m - i) * sorted_p[i]
        running_max = max(running_max, val)
        adj[i] = min(running_max, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return out


def collect_dataset_arrays(batch_size: int = 500) -> dict[str, Any]:
    """Load processed CSVs in parallel and extract patient-level & observation-level arrays."""
    tasks: list[tuple[str, list[str]]] = []
    for split_name, cfg in SPLIT_CONFIG.items():
        proc_dir = PROCESSED_DIR / cfg["processed_folder"]
        csv_files = sorted(str(p) for p in proc_dir.glob("*.csv"))
        for chunk in _chunk_list(csv_files, batch_size):
            tasks.append((split_name, chunk))

    n_cols = len(CLINICAL_COLUMNS)
    split_missing = {s: np.zeros(n_cols, dtype=np.int64) for s in SPLIT_CONFIG}
    split_total_obs = {s: 0 for s in SPLIT_CONFIG}
    split_pat_counts = {s: 0 for s in SPLIT_CONFIG}
    split_pat_sep = {s: 0 for s in SPLIT_CONFIG}
    split_sep_obs = {s: 0 for s in SPLIT_CONFIG}
    split_non_obs = {s: 0 for s in SPLIT_CONFIG}
    split_obs_lists: dict[str, list[np.ndarray]] = {s: [] for s in SPLIT_CONFIG}

    obs_sep_lists: list[list[np.ndarray]] = [[] for _ in range(n_cols)]
    obs_non_lists: list[list[np.ndarray]] = [[] for _ in range(n_cols)]

    pat_overall_chunks: list[np.ndarray] = []
    pat_sepsis_chunks: list[np.ndarray] = []
    pat_pre_sepsis_chunks: list[np.ndarray] = []
    pat_non_sepsis_chunks: list[np.ndarray] = []
    pat_is_sepsis_chunks: list[np.ndarray] = []
    pat_obs_chunks: list[np.ndarray] = []
    pat_ids_all: list[str] = []
    pat_splits_all: list[str] = []

    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_process_csv_batch, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            s = res["split_name"]
            split_missing[s] += res["split_missing"]
            split_total_obs[s] += res["split_total_obs"]
            n_b = len(res["pat_ids"])
            split_pat_counts[s] += n_b
            split_pat_sep[s] += int(res["pat_is_sepsis"].sum())
            split_sep_obs[s] += int(res["pat_sepsis_obs_counts"].sum())
            split_non_obs[s] += int(res["pat_non_sepsis_obs_counts"].sum())
            split_obs_lists[s].append(res["pat_obs_counts"])

            pat_ids_all.extend(res["pat_ids"])
            pat_splits_all.extend([s] * n_b)
            pat_is_sepsis_chunks.append(res["pat_is_sepsis"])
            pat_obs_chunks.append(res["pat_obs_counts"])
            pat_overall_chunks.append(res["pat_overall_mean"])
            pat_sepsis_chunks.append(res["pat_sepsis_mean"])
            pat_pre_sepsis_chunks.append(res["pat_pre_sepsis_mean"])
            pat_non_sepsis_chunks.append(res["pat_non_sepsis_mean"])

            for c in range(n_cols):
                if res["obs_sep"][c].size > 0:
                    obs_sep_lists[c].append(res["obs_sep"][c])
                if res["obs_non"][c].size > 0:
                    obs_non_lists[c].append(res["obs_non"][c])

    obs_sep_all = [
        np.concatenate(lst) if lst else np.empty(0, dtype=np.float64)
        for lst in obs_sep_lists
    ]
    obs_non_all = [
        np.concatenate(lst) if lst else np.empty(0, dtype=np.float64)
        for lst in obs_non_lists
    ]

    return {
        "split_missing": split_missing,
        "split_total_obs": split_total_obs,
        "split_pat_counts": split_pat_counts,
        "split_pat_sep": split_pat_sep,
        "split_sep_obs": split_sep_obs,
        "split_non_obs": split_non_obs,
        "split_obs_per_pat": {
            s: np.concatenate(split_obs_lists[s]) for s in SPLIT_CONFIG
        },
        "pat_ids": pat_ids_all,
        "pat_splits": pat_splits_all,
        "pat_is_sepsis": np.concatenate(pat_is_sepsis_chunks),
        "pat_obs_counts": np.concatenate(pat_obs_chunks),
        "pat_overall_mean": np.vstack(pat_overall_chunks),
        "pat_sepsis_mean": np.vstack(pat_sepsis_chunks),
        "pat_pre_sepsis_mean": np.vstack(pat_pre_sepsis_chunks),
        "pat_non_sepsis_mean": np.vstack(pat_non_sepsis_chunks),
        "obs_sep": obs_sep_all,
        "obs_non": obs_non_all,
    }


def analyze_clinical_variables(data: dict[str, Any]) -> dict[str, Any]:
    """Compute Task 1-5 statistics, patient-level tests, rankings, and correlations."""
    from scipy import stats

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # --- Task 1: Dataset Overview ---
    overview_rows = []
    for scope in ["Training Set A", "Training Set B", "Combined (Overall)"]:
        if scope == "Combined (Overall)":
            tot_pat = sum(data["split_pat_counts"].values())
            sep_pat = sum(data["split_pat_sep"].values())
            tot_obs = sum(data["split_total_obs"].values())
            sep_obs = sum(data["split_sep_obs"].values())
            non_obs = sum(data["split_non_obs"].values())
            obs_arr = data["pat_obs_counts"]
        else:
            tot_pat = data["split_pat_counts"][scope]
            sep_pat = data["split_pat_sep"][scope]
            tot_obs = data["split_total_obs"][scope]
            sep_obs = data["split_sep_obs"][scope]
            non_obs = data["split_non_obs"][scope]
            obs_arr = data["split_obs_per_pat"][scope]

        non_pat = tot_pat - sep_pat
        overview_rows.append(
            {
                "dataset": scope,
                "total_patients": tot_pat,
                "total_hourly_observations": tot_obs,
                "sepsis_positive_patients": sep_pat,
                "sepsis_positive_patient_pct": round(100.0 * sep_pat / tot_pat, 4),
                "non_sepsis_patients": non_pat,
                "non_sepsis_patient_pct": round(100.0 * non_pat / tot_pat, 4),
                "sepsis_positive_observations": sep_obs,
                "sepsis_positive_obs_pct": round(100.0 * sep_obs / tot_obs, 4),
                "non_sepsis_observations": non_obs,
                "non_sepsis_obs_pct": round(100.0 * non_obs / tot_obs, 4),
                "avg_obs_per_patient": round(float(np.mean(obs_arr)), 4),
                "median_obs_per_patient": float(np.median(obs_arr)),
                "min_obs_per_patient": int(np.min(obs_arr)),
                "max_obs_per_patient": int(np.max(obs_arr)),
            }
        )
    overview_df = pd.DataFrame(overview_rows)

    # --- Tasks 2, 3, 4: Per-variable missingness, observation stats, and patient-level inference ---
    tot_obs_all = sum(data["split_total_obs"].values())
    tot_obs_a = data["split_total_obs"]["Training Set A"]
    tot_obs_b = data["split_total_obs"]["Training Set B"]

    pat_sep_mat = data["pat_sepsis_mean"]
    pat_pre_mat = data["pat_pre_sepsis_mean"]
    pat_non_mat = data["pat_non_sepsis_mean"]
    is_sep_vec = data["pat_is_sepsis"] == 1

    records: list[dict[str, Any]] = []
    for idx, var in enumerate(CLINICAL_COLUMNS):
        meta = VARIABLE_METADATA[var]

        miss_a = int(data["split_missing"]["Training Set A"][idx])
        miss_b = int(data["split_missing"]["Training Set B"][idx])
        miss_all = miss_a + miss_b

        avail_a = tot_obs_a - miss_a
        avail_b = tot_obs_b - miss_b
        avail_all = tot_obs_all - miss_all

        miss_pct_all = round(100.0 * miss_all / tot_obs_all, 4)
        avail_pct_all = round(100.0 * avail_all / tot_obs_all, 4)
        avail_pct_a = round(100.0 * avail_a / tot_obs_a, 4)
        avail_pct_b = round(100.0 * avail_b / tot_obs_b, 4)

        # Observation-level arrays (SepsisLabel==1 vs SepsisLabel==0)
        obs_s = data["obs_sep"][idx]
        obs_n = data["obs_non"][idx]
        ds_obs_s = _describe_1d(obs_s)
        ds_obs_n = _describe_1d(obs_n)
        obs_cohens_d = _cohens_d(obs_s, obs_n)

        # Patient-level independent arrays:
        # Group 1: Sepsis patients during SepsisLabel==1 window (1 mean per patient)
        # Group 2: Non-sepsis patients across stay (1 mean per patient)
        pat_s = pat_sep_mat[is_sep_vec, idx]
        pat_s = pat_s[~np.isnan(pat_s)]

        pat_n = pat_non_mat[~is_sep_vec, idx]
        pat_n = pat_n[~np.isnan(pat_n)]

        ds_pat_s = _describe_1d(pat_s)
        ds_pat_n = _describe_1d(pat_n)
        pat_cohens_d = _cohens_d(pat_s, pat_n)

        if pat_s.size >= 10 and pat_n.size >= 10:
            mwu_res = stats.mannwhitneyu(pat_s, pat_n, alternative="two-sided", method="asymptotic")
            u_stat = float(mwu_res.statistic)
            p_raw = float(mwu_res.pvalue)
            r_rb = (2.0 * u_stat) / (pat_s.size * pat_n.size) - 1.0
        else:
            u_stat, p_raw, r_rb = float("nan"), float("nan"), float("nan")

        # Secondary paired within-patient Wilcoxon test (pre-sepsis vs sepsis window)
        pre_sub = pat_pre_mat[is_sep_vec, idx]
        post_sub = pat_sep_mat[is_sep_vec, idx]
        paired_mask = (~np.isnan(pre_sub)) & (~np.isnan(post_sub))
        paired_n, w_stat, w_p_raw, w_r_rb = _paired_wilcoxon_with_rb(
            post_sub[paired_mask], pre_sub[paired_mask]
        )

        records.append(
            {
                "variable": var,
                "full_name": meta["full_name"],
                "category": meta["category"],
                "unit": meta["unit"],
                # Missingness & availability
                "total_observations": tot_obs_all,
                "available_observations": avail_all,
                "missing_observations": miss_all,
                "missing_pct": miss_pct_all,
                "availability_pct": avail_pct_all,
                "availability_tier": classify_availability_tier(avail_pct_all),
                "set_a_available": avail_a,
                "set_a_missing": miss_a,
                "set_a_availability_pct": avail_pct_a,
                "set_b_available": avail_b,
                "set_b_missing": miss_b,
                "set_b_availability_pct": avail_pct_b,
                # Observation-level stats (SepsisLabel=1 vs SepsisLabel=0)
                "obs_sepsis_n": ds_obs_s["n"],
                "obs_sepsis_mean": ds_obs_s["mean"],
                "obs_sepsis_median": ds_obs_s["median"],
                "obs_sepsis_sd": ds_obs_s["sd"],
                "obs_sepsis_q25": ds_obs_s["q25"],
                "obs_sepsis_q75": ds_obs_s["q75"],
                "obs_sepsis_iqr": ds_obs_s["iqr"],
                "obs_non_sepsis_n": ds_obs_n["n"],
                "obs_non_sepsis_mean": ds_obs_n["mean"],
                "obs_non_sepsis_median": ds_obs_n["median"],
                "obs_non_sepsis_sd": ds_obs_n["sd"],
                "obs_non_sepsis_q25": ds_obs_n["q25"],
                "obs_non_sepsis_q75": ds_obs_n["q75"],
                "obs_non_sepsis_iqr": ds_obs_n["iqr"],
                "obs_mean_diff": ds_obs_s["mean"] - ds_obs_n["mean"],
                "obs_median_diff": ds_obs_s["median"] - ds_obs_n["median"],
                "obs_cohens_d": obs_cohens_d,
                # Patient-level independent comparison (Sepsis vs Non-Sepsis patients)
                "pat_sepsis_n": ds_pat_s["n"],
                "pat_sepsis_mean": ds_pat_s["mean"],
                "pat_sepsis_median": ds_pat_s["median"],
                "pat_sepsis_sd": ds_pat_s["sd"],
                "pat_sepsis_iqr": ds_pat_s["iqr"],
                "pat_non_sepsis_n": ds_pat_n["n"],
                "pat_non_sepsis_mean": ds_pat_n["mean"],
                "pat_non_sepsis_median": ds_pat_n["median"],
                "pat_non_sepsis_sd": ds_pat_n["sd"],
                "pat_non_sepsis_iqr": ds_pat_n["iqr"],
                "pat_mean_diff": ds_pat_s["mean"] - ds_pat_n["mean"],
                "pat_median_diff": ds_pat_s["median"] - ds_pat_n["median"],
                "pat_cohens_d": pat_cohens_d,
                "mwu_u_stat": u_stat,
                "mwu_p_raw": p_raw,
                "rank_biserial_r": r_rb,
                "abs_rank_biserial_r": abs(r_rb) if not np.isnan(r_rb) else np.nan,
                "effect_size_tier": _effect_tier(abs(r_rb) if not np.isnan(r_rb) else np.nan),
                "direction_in_sepsis": (
                    "Higher in Sepsis"
                    if (not np.isnan(r_rb) and r_rb > 0)
                    else ("Lower in Sepsis" if not np.isnan(r_rb) else "N/A")
                ),
                # Within-patient paired longitudinal check
                "paired_sepsis_patients_n": paired_n,
                "paired_pre_median": float(np.median(pre_sub[paired_mask])) if paired_n > 0 else np.nan,
                "paired_sepsis_median": float(np.median(post_sub[paired_mask])) if paired_n > 0 else np.nan,
                "wilcoxon_stat": w_stat,
                "wilcoxon_p_raw": w_p_raw,
                "paired_rank_biserial_r": w_r_rb,
                # Clinical priority metadata
                "clinical_monitoring_priority": meta["clinical_priority"],
                "clinical_rationale": meta["clinical_rationale"],
            }
        )

    summary_df = pd.DataFrame(records)

    # Multiple-testing corrections (Benjamini-Hochberg FDR and Holm-Bonferroni)
    valid_mwu = summary_df["mwu_p_raw"].notna()
    summary_df["mwu_p_fdr_bh"] = np.nan
    summary_df["mwu_p_holm"] = np.nan
    if valid_mwu.any():
        pvals = summary_df.loc[valid_mwu, "mwu_p_raw"].to_numpy()
        summary_df.loc[valid_mwu, "mwu_p_fdr_bh"] = stats.false_discovery_control(
            pvals, method="bh"
        )
        summary_df.loc[valid_mwu, "mwu_p_holm"] = _holm_adjust(pvals)
    summary_df["mwu_significant_fdr05"] = summary_df["mwu_p_fdr_bh"] < 0.05

    valid_wil = summary_df["wilcoxon_p_raw"].notna()
    summary_df["wilcoxon_p_fdr_bh"] = np.nan
    if valid_wil.any():
        wpvals = summary_df.loc[valid_wil, "wilcoxon_p_raw"].to_numpy()
        summary_df.loc[valid_wil, "wilcoxon_p_fdr_bh"] = stats.false_discovery_control(
            wpvals, method="bh"
        )

    # --- Task 5: Three Separate Rankings ---
    # A. Availability Ranking
    avail_sorted = summary_df.sort_values(
        ["availability_pct", "variable"], ascending=[False, True], ignore_index=True
    )
    avail_rank_map = {
        var: rank for rank, var in enumerate(avail_sorted["variable"], start=1)
    }
    summary_df["availability_rank"] = summary_df["variable"].map(avail_rank_map)

    # B. Sepsis Association Ranking (patient-level |rank_biserial_r|, then BH FDR p, then |pat_cohens_d|)
    assoc_sorted = summary_df.sort_values(
        ["abs_rank_biserial_r", "mwu_p_fdr_bh", "pat_cohens_d"],
        ascending=[False, True, False],
        na_position="last",
        ignore_index=True,
    )
    assoc_rank_map = {
        var: rank for rank, var in enumerate(assoc_sorted["variable"], start=1)
    }
    summary_df["sepsis_association_rank"] = summary_df["variable"].map(assoc_rank_map)

    # C. Clinical Monitoring Priority order helper
    priority_order = {PRIORITY_HIGH: 1, PRIORITY_MEDIUM: 2, PRIORITY_LOWER: 3}
    summary_df["priority_sort_key"] = summary_df["clinical_monitoring_priority"].map(
        priority_order
    )

    # --- Patient-Level Spearman Correlation Matrix ---
    pat_df_corr = pd.DataFrame(data["pat_overall_mean"], columns=CLINICAL_COLUMNS)
    corr_matrix = pat_df_corr.corr(method="spearman", min_periods=100)

    # --- Build & Save CSV Deliverables ---
    summary_df.drop(columns=["priority_sort_key"]).to_csv(
        CLINICAL_SUMMARY_CSV, index=False
    )

    missing_ranking_df = summary_df.sort_values("availability_rank")[
        [
            "availability_rank",
            "variable",
            "full_name",
            "category",
            "availability_tier",
            "total_observations",
            "available_observations",
            "missing_observations",
            "availability_pct",
            "missing_pct",
            "set_a_availability_pct",
            "set_b_availability_pct",
        ]
    ].reset_index(drop=True)
    missing_ranking_df.to_csv(MISSING_RANKING_CSV, index=False)

    sepsis_ranking_df = summary_df.sort_values("sepsis_association_rank")[
        [
            "sepsis_association_rank",
            "variable",
            "full_name",
            "category",
            "availability_pct",
            "availability_tier",
            "pat_sepsis_n",
            "pat_non_sepsis_n",
            "pat_sepsis_median",
            "pat_non_sepsis_median",
            "pat_median_diff",
            "pat_cohens_d",
            "rank_biserial_r",
            "abs_rank_biserial_r",
            "effect_size_tier",
            "direction_in_sepsis",
            "mwu_p_raw",
            "mwu_p_fdr_bh",
            "mwu_p_holm",
            "mwu_significant_fdr05",
            "paired_sepsis_patients_n",
            "paired_rank_biserial_r",
            "wilcoxon_p_fdr_bh",
        ]
    ].reset_index(drop=True)
    sepsis_ranking_df.to_csv(SEPSIS_RANKING_CSV, index=False)

    # --- Build Excel Workbook with exact 8 worksheets ---
    _build_clinical_excel_workbook(
        overview_df, summary_df, missing_ranking_df, sepsis_ranking_df
    )

    return {
        "overview_df": overview_df,
        "summary_df": summary_df,
        "missing_ranking_df": missing_ranking_df,
        "sepsis_ranking_df": sepsis_ranking_df,
        "corr_matrix": corr_matrix,
    }


def _write_table(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    df: pd.DataFrame,
    start_row: int,
    int_cols: set[str] | None = None,
    pct_cols: set[str] | None = None,
    sci_cols: set[str] | None = None,
) -> int:
    """Write a styled DataFrame table to an openpyxl worksheet."""
    int_cols = int_cols or set()
    pct_cols = pct_cols or set()
    sci_cols = sci_cols or set()

    for c_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=str(col_name))
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws.row_dimensions[start_row].height = 26

    for r_off, row in enumerate(df.itertuples(index=False), start=1):
        r_idx = start_row + r_off
        for c_off, (col_name, val) in enumerate(zip(df.columns, row), start=1):
            clean = None if (isinstance(val, float) and np.isnan(val)) else val
            cell = ws.cell(row=r_idx, column=c_off, value=clean)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            if r_off % 2 == 0:
                cell.fill = ZEBRA_FILL
            if col_name in int_cols and isinstance(clean, (int, float)):
                cell.number_format = "#,##0"
            elif col_name in pct_cols and isinstance(clean, (int, float)):
                cell.number_format = "0.00"
            elif col_name in sci_cols and isinstance(clean, (int, float)):
                cell.number_format = "0.00E+00"
            elif isinstance(clean, float):
                cell.number_format = "#,##0.0000"

    return start_row + len(df) + 2


def _setup_sheet(
    wb: openpyxl.Workbook, title: str, heading: str, subtitle: str, active: bool = False
) -> tuple[openpyxl.worksheet.worksheet.Worksheet, int]:
    ws = wb.active if active else wb.create_sheet(title=title)
    if active:
        ws.title = title
    ws["A1"] = heading
    ws["A1"].font = TITLE_FONT
    ws["A2"] = subtitle
    ws["A2"].font = NOTE_FONT
    return ws, 4


def _autofit(ws: openpyxl.worksheet.worksheet.Worksheet, max_w: int = 44) -> None:
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            if cell.row <= 2:
                continue
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[letter].width = min(max(max_len + 4, 12), max_w)


def _build_clinical_excel_workbook(
    overview_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    missing_ranking_df: pd.DataFrame,
    sepsis_ranking_df: pd.DataFrame,
) -> None:
    """Create ESTra_Clinical_Variable_Analysis.xlsx with all 8 required worksheets."""
    wb = openpyxl.Workbook()

    int_common = {
        "total_patients",
        "total_hourly_observations",
        "sepsis_positive_patients",
        "non_sepsis_patients",
        "sepsis_positive_observations",
        "non_sepsis_observations",
        "min_obs_per_patient",
        "max_obs_per_patient",
        "total_observations",
        "available_observations",
        "missing_observations",
        "set_a_available",
        "set_a_missing",
        "set_b_available",
        "set_b_missing",
        "obs_sepsis_n",
        "obs_non_sepsis_n",
        "pat_sepsis_n",
        "pat_non_sepsis_n",
        "paired_sepsis_patients_n",
        "availability_rank",
        "sepsis_association_rank",
    }
    pct_common = {
        "sepsis_positive_patient_pct",
        "non_sepsis_patient_pct",
        "sepsis_positive_obs_pct",
        "non_sepsis_obs_pct",
        "missing_pct",
        "availability_pct",
        "set_a_availability_pct",
        "set_b_availability_pct",
    }
    sci_common = {
        "mwu_p_raw",
        "mwu_p_fdr_bh",
        "mwu_p_holm",
        "wilcoxon_p_raw",
        "wilcoxon_p_fdr_bh",
    }

    # 1. Dataset Overview
    ws1, r = _setup_sheet(
        wb,
        "Dataset Overview",
        "ESTra — Clinical Variable Analysis: Dataset Overview",
        "PhysioNet 2019 Challenge cohort summary across Training Set A, Training Set B, and Combined. No imputation or normalization performed.",
        active=True,
    )
    r = _write_table(ws1, overview_df, r, int_cols=int_common, pct_cols=pct_common)

    ws1.cell(row=r, column=1, value="Predictor Taxonomy Summary (40 Clinical Variables)").font = SUBHEADER_FONT
    r += 1
    tax_df = (
        summary_df.groupby("category", as_index=False)
        .agg(
            variable_count=("variable", "count"),
            mean_availability_pct=("availability_pct", "mean"),
            high_avail_count=("availability_tier", lambda s: int((s == "High (>=80%)").sum())),
            moderate_avail_count=("availability_tier", lambda s: int((s == "Moderate (40-79.99%)").sum())),
            low_avail_count=("availability_tier", lambda s: int((s == "Low (<40%)").sum())),
        )
    )
    _write_table(
        ws1,
        tax_df,
        r,
        int_cols={"variable_count", "high_avail_count", "moderate_avail_count", "low_avail_count"},
        pct_cols={"mean_availability_pct"},
    )
    _autofit(ws1)

    # Helper columns for Vital Signs & Laboratory Analysis sheets
    domain_cols = [
        "variable",
        "full_name",
        "unit",
        "availability_pct",
        "availability_tier",
        "obs_sepsis_n",
        "obs_sepsis_mean",
        "obs_sepsis_median",
        "obs_sepsis_sd",
        "obs_sepsis_iqr",
        "obs_non_sepsis_n",
        "obs_non_sepsis_mean",
        "obs_non_sepsis_median",
        "obs_non_sepsis_sd",
        "obs_non_sepsis_iqr",
        "obs_mean_diff",
        "obs_median_diff",
        "pat_sepsis_median",
        "pat_non_sepsis_median",
        "rank_biserial_r",
        "mwu_p_fdr_bh",
        "clinical_monitoring_priority",
    ]

    # 2. Vital Signs Analysis
    ws2, r = _setup_sheet(
        wb,
        "Vital Signs Analysis",
        "ESTra — Vital Signs Analysis (8 Predictors)",
        "Observation-level distributions (SepsisLabel=1 vs 0) alongside patient-level effect size (rank_biserial_r) and FDR-corrected p-values.",
    )
    vitals_df = summary_df[summary_df["category"] == CAT_VITALS][domain_cols].sort_values(
        "availability_pct", ascending=False
    )
    _write_table(ws2, vitals_df, r, int_cols=int_common, pct_cols=pct_common, sci_cols=sci_common)
    _autofit(ws2)

    # 3. Laboratory Analysis
    ws3, r = _setup_sheet(
        wb,
        "Laboratory Analysis",
        "ESTra — Laboratory Measurements Analysis (26 Predictors)",
        "Observation-level distributions (SepsisLabel=1 vs 0) alongside patient-level effect size (rank_biserial_r) and FDR-corrected p-values.",
    )
    labs_df = summary_df[summary_df["category"] == CAT_LABS][domain_cols].sort_values(
        "availability_pct", ascending=False
    )
    _write_table(ws3, labs_df, r, int_cols=int_common, pct_cols=pct_common, sci_cols=sci_common)
    _autofit(ws3)

    # 4. Missing Value Analysis
    ws4, r = _setup_sheet(
        wb,
        "Missing Value Analysis",
        "ESTra — Missing Value Analysis (All 40 Predictors)",
        "Availability tiers: High (>=80%), Moderate (40-79.99%), Low (<40%). Variables with high missingness are retained for clinical/informative-missingness evaluation.",
    )
    miss_cols = [
        "variable",
        "full_name",
        "category",
        "total_observations",
        "available_observations",
        "missing_observations",
        "availability_pct",
        "missing_pct",
        "availability_tier",
        "set_a_available",
        "set_a_missing",
        "set_a_availability_pct",
        "set_b_available",
        "set_b_missing",
        "set_b_availability_pct",
    ]
    _write_table(
        ws4,
        summary_df[miss_cols].sort_values("missing_pct", ascending=False),
        r,
        int_cols=int_common,
        pct_cols=pct_common,
    )
    _autofit(ws4)

    # 5. Availability Ranking
    ws5, r = _setup_sheet(
        wb,
        "Availability Ranking",
        "ESTra — Data Availability Ranking (Rank 1 = Highest Availability)",
        "Note: Data availability reflects bedside measurement frequency, NOT predictive importance.",
    )
    _write_table(ws5, missing_ranking_df, r, int_cols=int_common, pct_cols=pct_common)
    _autofit(ws5)

    # 6. Sepsis Association Ranking
    ws6, r = _setup_sheet(
        wb,
        "Sepsis Association Ranking",
        "ESTra — Patient-Level Sepsis Association Ranking",
        "Ranked by patient-level absolute rank-biserial correlation from independent Mann-Whitney U tests (per-patient means). Statistical association does NOT prove predictive importance.",
    )
    _write_table(
        ws6,
        sepsis_ranking_df,
        r,
        int_cols=int_common,
        pct_cols=pct_common,
        sci_cols=sci_common,
    )
    _autofit(ws6)

    # 7. Clinical Priority
    ws7, r = _setup_sheet(
        wb,
        "Clinical Priority",
        "ESTra — Clinical Monitoring Priority Classification",
        "Prioritization based on Sepsis-3/SOFA/SIRS clinical relevance, availability, and observed patterns. Explicitly distinct from ML predictive performance.",
    )
    prio_df = summary_df.sort_values(
        ["priority_sort_key", "sepsis_association_rank"]
    )[
        [
            "clinical_monitoring_priority",
            "variable",
            "full_name",
            "category",
            "availability_pct",
            "availability_tier",
            "availability_rank",
            "rank_biserial_r",
            "effect_size_tier",
            "sepsis_association_rank",
            "clinical_rationale",
        ]
    ]
    _write_table(ws7, prio_df, r, int_cols=int_common, pct_cols=pct_common)
    _autofit(ws7, max_w=64)

    # 8. Statistical Results
    ws8, r = _setup_sheet(
        wb,
        "Statistical Results",
        "ESTra — Complete Observation-Level & Patient-Level Statistical Results",
        "Includes observation-level summaries plus independent patient-level Mann-Whitney U tests (BH-FDR & Holm corrected) and paired within-patient Wilcoxon tests.",
    )
    stat_cols = [
        "variable",
        "category",
        "obs_sepsis_n",
        "obs_sepsis_mean",
        "obs_sepsis_median",
        "obs_sepsis_sd",
        "obs_sepsis_iqr",
        "obs_non_sepsis_n",
        "obs_non_sepsis_mean",
        "obs_non_sepsis_median",
        "obs_non_sepsis_sd",
        "obs_non_sepsis_iqr",
        "obs_cohens_d",
        "pat_sepsis_n",
        "pat_sepsis_mean",
        "pat_sepsis_median",
        "pat_non_sepsis_n",
        "pat_non_sepsis_mean",
        "pat_non_sepsis_median",
        "pat_cohens_d",
        "mwu_u_stat",
        "mwu_p_raw",
        "mwu_p_fdr_bh",
        "mwu_p_holm",
        "rank_biserial_r",
        "effect_size_tier",
        "paired_sepsis_patients_n",
        "paired_pre_median",
        "paired_sepsis_median",
        "wilcoxon_stat",
        "wilcoxon_p_raw",
        "wilcoxon_p_fdr_bh",
        "paired_rank_biserial_r",
    ]
    _write_table(
        ws8,
        summary_df[stat_cols].sort_values("variable"),
        r,
        int_cols=int_common,
        pct_cols=pct_common,
        sci_cols=sci_common,
    )
    _autofit(ws8)

    wb.save(CLINICAL_EXCEL_PATH)
