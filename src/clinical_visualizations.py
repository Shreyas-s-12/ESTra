"""Publication-quality Matplotlib & Seaborn visualizations for ESTra clinical analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

from clinical_metadata import CAT_DEMO_ICU, CAT_LABS, CAT_VITALS
from config import CLINICAL_COLUMNS, RESULTS_DIR

FIGURES_DIR = RESULTS_DIR / "figures"

CATEGORY_COLORS = {
    CAT_VITALS: "#1F77B4",
    CAT_LABS: "#D62728",
    CAT_DEMO_ICU: "#2CA02C",
}

TIER_COLORS = {
    "High (>=80%)": "#2E7D32",
    "Moderate (40-79.99%)": "#EF6C00",
    "Low (<40%)": "#C62828",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def plot_missing_value_heatmap(
    summary_df: pd.DataFrame, data: dict[str, Any]
) -> Path:
    """Plot missingness % across Set A, Set B, and Overall alongside a 30-patient sparsity map."""
    ordered = summary_df.sort_values("missing_pct", ascending=False).copy()
    heat_df = pd.DataFrame(
        {
            "Training Set A": 100.0 - ordered["set_a_availability_pct"].to_numpy(),
            "Training Set B": 100.0 - ordered["set_b_availability_pct"].to_numpy(),
            "Combined": ordered["missing_pct"].to_numpy(),
        },
        index=ordered["variable"],
    )

    # Sample 30 patients (15 Set A, 15 Set B) patient-level variable availability (1=present, 0=missing)
    pat_mat = data["pat_overall_mean"]
    splits = np.array(data["pat_splits"])
    idx_a = np.where(splits == "Training Set A")[0][:15]
    idx_b = np.where(splits == "Training Set B")[0][:15]
    sample_idx = np.concatenate([idx_a, idx_b])
    var_order_idx = [CLINICAL_COLUMNS.index(v) for v in ordered["variable"]]
    presence_sample = (~np.isnan(pat_mat[sample_idx][:, var_order_idx])).astype(float).T

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14, 11),
        gridspec_kw={"width_ratios": [1.0, 1.35]},
    )

    sns.heatmap(
        heat_df,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Missing Observations (%)"},
        ax=ax1,
        annot_kws={"size": 8},
    )
    ax1.set_title("Missing Value Percentage by Split")
    ax1.set_ylabel("Clinical Predictor (Sorted by Missingness)")

    sns.heatmap(
        presence_sample,
        cmap=sns.color_palette(["#ECEFF1", "#1565C0"]),
        cbar=False,
        yticklabels=ordered["variable"].tolist(),
        xticklabels=[f"A{i+1}" for i in range(15)] + [f"B{i+1}" for i in range(15)],
        linewidths=0.3,
        linecolor="#FFFFFF",
        ax=ax2,
    )
    ax2.set_title("Patient-Level Availability Pattern (30 Sampled Patients)")
    ax2.set_xlabel("Sampled ICU Patients (Blue = Recorded >=1x, Gray = Entirely Missing)")
    ax2.axvline(15, color="#D32F2F", linestyle="--", linewidth=1.5)
    ax2.tick_params(axis="x", rotation=45)

    fig.suptitle(
        "ESTra — Clinical Variable Missingness Profile (40 Predictors, Raw Data)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = FIGURES_DIR / "01_missing_value_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_availability_barchart(summary_df: pd.DataFrame) -> Path:
    """Plot horizontal bar chart of all 40 clinical variables ranked by availability %."""
    ordered = summary_df.sort_values("availability_pct", ascending=True).copy()
    colors = [TIER_COLORS[t] for t in ordered["availability_tier"]]

    fig, ax = plt.subplots(figsize=(11, 10.5))
    bars = ax.barh(ordered["variable"], ordered["availability_pct"], color=colors, edgecolor="none")

    ax.axvline(80.0, color="#1B5E20", linestyle="--", linewidth=1.3, label="High Threshold (80%)")
    ax.axvline(40.0, color="#E65100", linestyle="--", linewidth=1.3, label="Moderate Threshold (40%)")

    for bar, val in zip(bars, ordered["availability_pct"]):
        ax.text(
            min(val + 1.0, 101.2),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=8,
        )

    ax.set_xlim(0, 112)
    ax.set_xlabel("Observation Availability (%) across 1,552,210 ICU Hours")
    ax.set_title("ESTra — Clinical Variable Data Availability Ranking (All 40 Predictors)")

    legend_handles = [
        Patch(facecolor=TIER_COLORS["High (>=80%)"], label="High (>=80%)"),
        Patch(facecolor=TIER_COLORS["Moderate (40-79.99%)"], label="Moderate (40-79.99%)"),
        Patch(facecolor=TIER_COLORS["Low (<40%)"], label="Low (<40%)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, title="Availability Tier")
    fig.tight_layout()
    out = FIGURES_DIR / "02_variable_availability_barchart.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sepsis_vs_nonsepsis_comparison(
    summary_df: pd.DataFrame, data: dict[str, Any]
) -> Path:
    """Plot patient-level boxplot comparisons for top 8 sepsis-associated clinical predictors."""
    top8 = (
        summary_df[summary_df["variable"] != "ICULOS"]
        .sort_values("abs_rank_biserial_r", ascending=False)
        .head(8)
    )

    pat_sep = data["pat_sepsis_mean"]
    pat_non = data["pat_non_sepsis_mean"]
    is_sep = data["pat_is_sepsis"] == 1

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    axes = axes.ravel()

    for ax, (_, row) in zip(axes, top8.iterrows()):
        var = row["variable"]
        c_idx = CLINICAL_COLUMNS.index(var)

        s_vals = pat_sep[is_sep, c_idx]
        s_vals = s_vals[~np.isnan(s_vals)]
        n_vals = pat_non[~is_sep, c_idx]
        n_vals = n_vals[~np.isnan(n_vals)]

        # Display window 1st-99th percentile for readability without modifying data
        combined = np.concatenate([s_vals, n_vals])
        lo, hi = np.percentile(combined, [1, 99])

        plot_df = pd.DataFrame(
            {
                "Group": ["Non-Sepsis"] * len(n_vals) + ["Sepsis"] * len(s_vals),
                "Patient Mean": np.concatenate([n_vals, s_vals]),
            }
        )
        sns.boxplot(
            data=plot_df,
            x="Group",
            y="Patient Mean",
            hue="Group",
            palette={"Non-Sepsis": "#457B9D", "Sepsis": "#E63946"},
            showfliers=False,
            legend=False,
            ax=ax,
        )
        ax.set_ylim(lo - 0.05 * (hi - lo + 1e-9), hi + 0.08 * (hi - lo + 1e-9))
        ax.set_title(
            f"{var} ({row['unit']})\nr_rb={row['rank_biserial_r']:+.3f}, FDR p={row['mwu_p_fdr_bh']:.1e}",
            fontsize=10,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Per-Patient Mean")

    fig.suptitle(
        "ESTra — Sepsis vs Non-Sepsis Patient-Level Comparisons (Top 8 Physiological/Lab Variables)\n"
        "Boxes show per-patient means (IQR & median; outliers suppressed at 1st-99th pct display limits)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "03_sepsis_vs_nonsepsis_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_vital_signs_distributions(
    summary_df: pd.DataFrame, data: dict[str, Any]
) -> Path:
    """Plot KDE distributions for all 8 vital signs comparing SepsisLabel=1 vs 0 observations."""
    vitals = [v for v in CLINICAL_COLUMNS if summary_df.set_index("variable").loc[v, "category"] == CAT_VITALS]
    rng = np.random.default_rng(42)
    summ_idx = summary_df.set_index("variable")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    axes = axes.ravel()

    for ax, var in zip(axes, vitals):
        c_idx = CLINICAL_COLUMNS.index(var)
        s_vals = data["obs_sep"][c_idx]
        n_vals = data["obs_non"][c_idx]

        # Subsample large arrays cleanly only for smooth KDE plotting (stats use 100% of data)
        if n_vals.size > 150000:
            n_plot = rng.choice(n_vals, size=150000, replace=False)
        else:
            n_plot = n_vals
        s_plot = s_vals if s_vals.size <= 150000 else rng.choice(s_vals, size=150000, replace=False)

        lo, hi = np.percentile(np.concatenate([s_plot, n_plot]), [0.5, 99.5])
        s_clip = s_plot[(s_plot >= lo) & (s_plot <= hi)]
        n_clip = n_plot[(n_plot >= lo) & (n_plot <= hi)]

        sns.kdeplot(n_clip, color="#1D3557", fill=True, alpha=0.25, linewidth=1.8, label="SepsisLabel=0", ax=ax)
        sns.kdeplot(s_clip, color="#D62828", fill=True, alpha=0.25, linewidth=1.8, label="SepsisLabel=1", ax=ax)

        row = summ_idx.loc[var]
        ax.axvline(row["obs_non_sepsis_median"], color="#1D3557", linestyle="--", linewidth=1.1)
        ax.axvline(row["obs_sepsis_median"], color="#D62828", linestyle="--", linewidth=1.1)
        ax.set_title(
            f"{var} ({row['unit']})\nMed: {row['obs_non_sepsis_median']:.1f} vs {row['obs_sepsis_median']:.1f}",
            fontsize=10,
        )
        ax.set_xlabel(row["unit"])
        ax.set_ylabel("Density")

    axes[0].legend(loc="upper right", frameon=True, fontsize=8)
    fig.suptitle(
        "ESTra — Vital Signs Hourly Observation Distributions (SepsisLabel=1 vs SepsisLabel=0)\n"
        "Dashed lines indicate exact group medians; plots clipped at 0.5th-99.5th percentiles for visual clarity",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "04_vital_signs_distributions.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame, summary_df: pd.DataFrame
) -> Path:
    """Plot patient-level Spearman rank correlation heatmap across clinical variables."""
    # Focus on variables with >= 5% availability (or top 28 variables) so pairwise n is robust,
    # while noting ultra-sparse variables (<5% availability) are excluded from the dense grid.
    avail_map = summary_df.set_index("variable")["availability_pct"]
    selected_vars = [v for v in CLINICAL_COLUMNS if avail_map[v] >= 2.0]
    sub_corr = corr_matrix.loc[selected_vars, selected_vars]

    mask = np.triu(np.ones_like(sub_corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        sub_corr,
        mask=mask,
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.85,
        vmax=0.85,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.75, "label": "Patient-Level Spearman Correlation (rho)"},
        ax=ax,
    )
    ax.set_title(
        f"ESTra — Patient-Level Spearman Correlation Heatmap ({len(selected_vars)} Variables with >=2% Availability)\n"
        "Computed from per-patient stay means across 40,336 patients (min_periods=100)",
        fontsize=12,
        fontweight="bold",
    )
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    out = FIGURES_DIR / "05_correlation_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_variable_rankings(summary_df: pd.DataFrame) -> Path:
    """Plot Top 20 Sepsis Association Ranking and Availability vs Effect Size Quadrant."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.5))

    # Panel A: Top 20 by patient-level |rank_biserial_r|
    top20 = summary_df.sort_values("sepsis_association_rank").head(20).iloc[::-1]
    colors = [CATEGORY_COLORS[c] for c in top20["category"]]
    bars = ax1.barh(top20["variable"], top20["abs_rank_biserial_r"], color=colors)
    for bar, (_, row) in zip(bars, top20.iterrows()):
        sign = "+" if row["rank_biserial_r"] >= 0 else "-"
        ax1.text(
            row["abs_rank_biserial_r"] + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{row['abs_rank_biserial_r']:.3f} ({sign})",
            va="center",
            fontsize=8,
        )
    ax1.set_xlim(0, top20["abs_rank_biserial_r"].max() * 1.22)
    ax1.set_xlabel("|Rank-Biserial Correlation| (Patient-Level Mann-Whitney U)")
    ax1.set_title("A. Top 20 Variables by Sepsis Statistical Association")
    cat_handles = [Patch(facecolor=col, label=lbl) for lbl, col in CATEGORY_COLORS.items()]
    ax1.legend(handles=cat_handles, loc="lower right", fontsize=8, frameon=True)

    # Panel B: Availability % vs |Rank-Biserial r|
    for cat, col in CATEGORY_COLORS.items():
        sub = summary_df[summary_df["category"] == cat]
        ax2.scatter(
            sub["availability_pct"],
            sub["abs_rank_biserial_r"],
            color=col,
            s=65,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.6,
            label=cat,
        )

    # Label notable variables without excessive overlap
    to_label = set(summary_df.sort_values("sepsis_association_rank").head(12)["variable"]) | {
        "Lactate", "WBC", "MAP", "SBP", "HR", "Resp", "Temp", "O2Sat", "Age", "EtCO2"
    }
    for _, row in summary_df[summary_df["variable"].isin(to_label)].iterrows():
        ax2.annotate(
            row["variable"],
            (row["availability_pct"], row["abs_rank_biserial_r"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

    ax2.axvline(80.0, color="#2E7D32", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.axvline(40.0, color="#EF6C00", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.axhline(0.147, color="#616161", linestyle=":", linewidth=1.1, label="Small Effect (0.147)")
    ax2.set_xlabel("Data Availability (%)")
    ax2.set_ylabel("|Rank-Biserial Correlation| (Patient-Level)")
    ax2.set_title("B. Data Availability vs. Statistical Association")
    ax2.legend(loc="upper left", fontsize=8, frameon=True)

    fig.suptitle(
        "ESTra — Clinical Variable Rankings (Statistical Association != Predictive Importance)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_DIR / "06_variable_rankings_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_visualizations(
    analysis_out: dict[str, Any], data: dict[str, Any]
) -> list[Path]:
    """Generate and save all 6 visualizations into results/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _configure_style()
    summary_df = analysis_out["summary_df"]
    corr_matrix = analysis_out["corr_matrix"]

    return [
        plot_missing_value_heatmap(summary_df, data),
        plot_availability_barchart(summary_df),
        plot_sepsis_vs_nonsepsis_comparison(summary_df, data),
        plot_vital_signs_distributions(summary_df, data),
        plot_correlation_heatmap(corr_matrix, summary_df),
        plot_variable_rankings(summary_df),
    ]
