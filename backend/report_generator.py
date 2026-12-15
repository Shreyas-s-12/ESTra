"""Exportable PDF & CSV Patient Clinical Intelligence Analysis Report Generator."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import RESEARCH_DISCLAIMER, ensure_app_directories


def _save_probability_chart_png(pred_res: Dict[str, Any], out_path: Path) -> None:
    df = pred_res["predictions_df"]
    hrs = df["Hour"].to_numpy()
    probs = df["PredictedProbability"].to_numpy()
    thresh = float(pred_res["threshold"])

    fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=150)
    ax.plot(hrs, probs, color="#2563EB", linewidth=1.9, label="Predicted Probability")
    ax.axhline(thresh, color="#D97706", linestyle="--", linewidth=1.3, label=f"Threshold ({thresh:.2f})")
    hi = probs >= thresh
    if hi.any():
        ax.scatter(hrs[hi], probs[hi], color="#D97706", s=18, zorder=4, label="Predicted Positive")
    if "ActualSepsisLabel" in df.columns:
        sm = df["ActualSepsisLabel"].to_numpy() == 1
        if sm.any():
            ax.fill_between(hrs, 0, 1, where=sm, color="#DC2626", alpha=0.14, label="Actual SepsisLabel=1")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(f"Hourly Predicted Sepsis Probability — {pred_res['patient_id']} ({pred_res['dataset']})")
    ax.set_xlabel("ICU Hour")
    ax.set_ylabel("Predicted Probability")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="#FFFFFF")
    plt.close(fig)


def _save_clinical_timeline_png(pred_res: Dict[str, Any], out_path: Path) -> None:
    df = pred_res["patient_df"]
    vars_plot = [v for v in ("HR", "MAP", "O2Sat", "Resp") if v in df.columns and df[v].notna().any()]
    if not vars_plot:
        vars_plot = ["HR"]
    fig, axes = plt.subplots(len(vars_plot), 1, figsize=(7.6, max(2.8, 1.45 * len(vars_plot))), sharex=True, dpi=150)
    if len(vars_plot) == 1:
        axes = [axes]
    palette = ["#2563EB", "#06B6D4", "#16A34A", "#D97706"]
    for idx, (ax, var) in enumerate(zip(axes, vars_plot)):
        sub = df[["Hour", var]].dropna()
        ax.plot(sub["Hour"], sub[var], marker="o", markersize=2.5, linewidth=1.5, color=palette[idx % len(palette)])
        ax.set_ylabel(var, fontsize=8.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_title(f"Synchronized Vital Sign Timeline — {pred_res['patient_id']}")
    axes[-1].set_xlabel("ICU Hour")
    fig.tight_layout()
    fig.savefig(out_path, facecolor="#FFFFFF")
    plt.close(fig)


def _save_shap_bar_png(patient_shap: Dict[str, Any], out_path: Path) -> None:
    top10 = patient_shap["ranking_df"].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 3.2), dpi=150)
    cols = ["#DC2626" if v > 0 else "#2563EB" for v in top10["hour_shap"]]
    ax.barh(top10["feature"], top10["mean_abs_shap"], color=cols)
    ax.set_title(f"Top 10 Individual SHAP Feature Contributions — {patient_shap['patient_id']} (Red=Increases Prob at Hr {patient_shap['selected_hour']})")
    ax.set_xlabel("Mean |SHAP| (XGBoost Attribution, Not Causation)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="#FFFFFF")
    plt.close(fig)


def _save_comparison_png(comp: Dict[str, Any], out_path: Path) -> None:
    p1 = comp["patient1"]["pred"]
    p2 = comp["patient2"]["pred"]
    a1 = comp["aligned"]["df1_aligned"]
    a2 = comp["aligned"]["df2_aligned"]

    fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.4), dpi=150)
    axes[0].plot(a1["AlignedHour"], a1["PredictedProbability"], color="#2563EB", linewidth=1.7, label=f"{p1['patient_id']} (Prob)")
    axes[0].plot(a2["AlignedHour"], a2["PredictedProbability"], color="#DC2626", linewidth=1.7, label=f"{p2['patient_id']} (Prob)")
    axes[0].axhline(comp["threshold"], color="#D97706", linestyle="--", linewidth=1.1, label="Threshold")
    axes[0].set_ylabel("Prob")
    axes[0].set_title(f"Aligned Patient Comparison: {p1['patient_id']} vs {p2['patient_id']}")
    axes[0].legend(loc="upper left", fontsize=7.5)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    for ax, var in ((axes[1], "HR"), (axes[2], "MAP")):
        if var in a1.columns:
            s1 = a1[["AlignedHour", var]].dropna()
            ax.plot(s1["AlignedHour"], s1[var], marker="o", markersize=2.2, linewidth=1.4, color="#2563EB", label=p1["patient_id"])
        if var in a2.columns:
            s2 = a2[["AlignedHour", var]].dropna()
            ax.plot(s2["AlignedHour"], s2[var], marker="s", markersize=2.2, linewidth=1.4, color="#DC2626", label=p2["patient_id"])
        ax.set_ylabel(var)
        ax.legend(loc="upper left", fontsize=7.5)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[2].set_xlabel(comp["aligned"]["x_label"])
    fig.tight_layout()
    fig.savefig(out_path, facecolor="#FFFFFF")
    plt.close(fig)


def export_patient_analysis_pdf(
    output_path: Path,
    pred_res: Dict[str, Any],
    curve_info: Dict[str, Any],
    window_12h: Dict[str, Any],
    patient_shap: Optional[Dict[str, Any]],
    organ_summary: Dict[str, Any],
    summary_res: Dict[str, Any],
    model_metadata: Dict[str, Any],
    comparison: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export a complete multi-page explainable patient clinical intelligence PDF report."""
    ensure_app_directories()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("ESTraTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=6)
    h2_st = ParagraphStyle("ESTraH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#1D4ED8"), spaceBefore=10, spaceAfter=4)
    body_st = ParagraphStyle("ESTraBody", parent=styles["BodyText"], fontSize=9.0, leading=13, textColor=colors.HexColor("#1E293B"))
    warn_st = ParagraphStyle("ESTraWarn", parent=styles["BodyText"], fontSize=8.3, leading=11, textColor=colors.HexColor("#92400E"))

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        prob_png = tmp / "prob.png"
        clin_png = tmp / "clin.png"
        _save_probability_chart_png(pred_res, prob_png)
        _save_clinical_timeline_png(pred_res, clin_png)

        shap_png = tmp / "shap.png"
        if patient_shap is not None and not patient_shap["ranking_df"].empty:
            _save_shap_bar_png(patient_shap, shap_png)

        comp_png = tmp / "comp.png"
        if comparison is not None:
            _save_comparison_png(comparison, comp_png)

        story: List[Any] = []
        story.append(Paragraph("ESTra — Explainable Patient Clinical Intelligence Report", title_st))
        story.append(Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Patient ID: <b>{pred_res['patient_id']}</b> | Source: <b>{pred_res['dataset']}</b> | "
            f"Observations: <b>{curve_info['total_observations']} hrs</b>",
            body_st,
        ))
        story.append(Spacer(1, 6))
        story.append(Paragraph(f"<b>DISCLAIMER:</b> {RESEARCH_DISCLAIMER}", warn_st))
        story.append(Spacer(1, 10))

        # Plain-Language Patient Summary (Sections 1-13) up front when available
        plain_secs = summary_res.get("plain_sections") if isinstance(summary_res, dict) else None
        if plain_secs:
            story.append(Paragraph("Plain-Language Patient Summary (Everyday English)", h2_st))
            for heading, text_body in plain_secs:
                story.append(Paragraph(f"<b>{heading}</b>", body_st))
                story.append(Paragraph(str(text_body).replace("\n", "<br/>"), body_st))
                story.append(Spacer(1, 3))
            story.append(PageBreak())

        # Model & Preprocessing Context Table
        story.append(Paragraph("1. Dataset, Preprocessing & Model Metadata (Technical Reference)", h2_st))
        prep_cfg = model_metadata.get("preprocessing_config", {})
        meta_rows = [
            ["Field", "Value"],
            ["Model Name / Version", f"{model_metadata.get('model_name', 'ESTra XGBoost')} (v{model_metadata.get('model_version', '1.0.0')})"],
            ["Model Training Scope & Split", f"{model_metadata.get('dataset_scope', 'Combined (A + B)')} ({model_metadata.get('split_ratio', '70/30')}, seed={model_metadata.get('random_state', 42)})"],
            ["Preprocessing Methodology", f"Imputation={prep_cfg.get('imputation_strategy', 'patient_ffill_then_median')} | Scaling={prep_cfg.get('scaling_strategy', 'standard')} (Fit strictly on train)"],
            ["Input Features / Classification Threshold", f"{model_metadata.get('feature_count', 80)} features | Threshold = {pred_res['threshold']:.2f}"],
        ]
        t_meta = Table(meta_rows, colWidths=[2.3 * inch, 4.9 * inch])
        t_meta.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(t_meta)
        story.append(Spacer(1, 8))

        # Probability Chart & Explanation
        story.append(Paragraph("2. Individual Patient Analysis & Predicted Probability Trend", h2_st))
        story.append(Image(str(prob_png), width=7.1 * inch, height=2.8 * inch))
        story.append(Spacer(1, 4))
        story.append(Paragraph(curve_info["narrative"], body_st))
        story.append(Spacer(1, 8))

        # Synchronized Clinical Timeline
        story.append(Paragraph("3. Clinical Variable Timeline", h2_st))
        story.append(Image(str(clin_png), width=7.1 * inch, height=3.2 * inch))
        story.append(PageBreak())

        # 12-Hour Historical Table
        story.append(Paragraph(f"4. Twelve-Hour Historical Clinical Timeline ({window_12h['window_note']})", h2_st))
        t12_df = window_12h["table_df"].fillna("--")
        t12_cols = list(t12_df.columns)[:12]
        t12_data = [t12_cols] + [[str(v) for v in row] for row in t12_df[t12_cols].itertuples(index=False)]
        col_w = 7.2 * inch / max(1, len(t12_cols))
        t12 = Table(t12_data, colWidths=[col_w] * len(t12_cols))
        t12.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 6.8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(t12)
        story.append(Spacer(1, 6))
        story.append(Paragraph(window_12h["narrative"], body_st))
        story.append(Spacer(1, 8))

        # Top 10 SHAP Table & Figure
        if patient_shap is not None and not patient_shap["ranking_df"].empty:
            story.append(Paragraph("5. Top 10 SHAP Feature Contributions", h2_st))
            if shap_png.is_file():
                story.append(Image(str(shap_png), width=7.0 * inch, height=3.0 * inch))
                story.append(Spacer(1, 4))
            top10 = patient_shap["ranking_df"].head(10)
            s_rows = [["Rank", "Feature", "Description", "Mean |SHAP|", f"Hr {patient_shap['selected_hour']} SHAP", "Value"]]
            for r in top10.itertuples(index=False):
                s_rows.append([str(r.rank), str(r.feature), str(r.description)[:38], f"{r.mean_abs_shap:.4f}", f"{r.hour_shap:+.4f}", str(r.patient_value_at_hour)])
            t_s = Table(s_rows, colWidths=[0.45 * inch, 1.15 * inch, 2.5 * inch, 0.9 * inch, 0.9 * inch, 1.3 * inch])
            t_s.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ]))
            story.append(t_s)
            story.append(Spacer(1, 8))

        # Organ System Analysis
        story.append(Paragraph("6. Physiological System Signal Summary (Research Overview)", h2_st))
        story.append(Paragraph(organ_summary["strongest_signal_summary"], body_st))
        story.append(Spacer(1, 4))
        org_rows = [["System", "Available Vars", "Signal Intensity", "Summary & Changes"]]
        for sname, sdict in organ_summary["systems"].items():
            org_rows.append([
                sname,
                f"{sdict['available_variables']}/{sdict['total_variables']}",
                f"{sdict['signal_intensity_z']:.2f}" if sdict["sufficient_data"] else "N/A",
                f"{sdict['status_summary']} {sdict['changes_summary']}"[:85],
            ])
        t_org = Table(org_rows, colWidths=[1.5 * inch, 0.9 * inch, 0.95 * inch, 3.85 * inch])
        t_org.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ]))
        story.append(t_org)

        # Patient Comparison (if loaded)
        if comparison is not None:
            story.append(PageBreak())
            story.append(Paragraph(f"7. Patient Comparison ({comparison['cohort_mode']})", h2_st))
            if comp_png.is_file():
                story.append(Image(str(comp_png), width=7.1 * inch, height=4.5 * inch))
                story.append(Spacer(1, 6))
            ov_df = comparison["overview_df"]
            c_rows = [list(ov_df.columns)] + [[str(x) for x in r] for r in ov_df.itertuples(index=False)]
            t_comp = Table(c_rows, colWidths=[2.2 * inch, 2.5 * inch, 2.5 * inch])
            t_comp.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ]))
            story.append(t_comp)
            story.append(Spacer(1, 6))
            for f_line in comparison["findings"]:
                story.append(Paragraph(f"• {f_line}", body_st))

        # Full Automatic Clinical Summary Sections A–M
        story.append(PageBreak())
        story.append(Paragraph("8. Automated Clinical Intelligence Summary & Limitations", h2_st))
        for heading, text_body in summary_res["sections"]:
            story.append(Paragraph(f"<b>{heading}</b>", body_st))
            story.append(Paragraph(text_body.replace("\n", "<br/>"), body_st))
            story.append(Spacer(1, 4))

        doc = SimpleDocTemplate(str(output_path), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.55 * inch, bottomMargin=0.55 * inch)
        doc.build(story)

    return output_path
