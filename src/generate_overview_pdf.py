"""Generate a comprehensive PDF overview of Sepsis, ESTra vital signs, and XGBoost/LSTM/GRU."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import RESULTS_DIR

FIGURES_DIR = RESULTS_DIR / "figures"
PDF_PATH = RESULTS_DIR / "ESTra_Sepsis_and_ML_Models_Overview.pdf"

NAVY = colors.HexColor("#1F4E78")
BLUE_ACCENT = colors.HexColor("#2E75B6")
LIGHT_BLUE = colors.HexColor("#EAF2F8")
SOFT_GRAY = colors.HexColor("#F7F9FB")
BORDER_GRAY = colors.HexColor("#D0D7DE")
DARK_TEXT = colors.HexColor("#1F2328")
MUTED_TEXT = colors.HexColor("#57606A")
ALERT_BG = colors.HexColor("#FFF8E7")
ALERT_BORDER = colors.HexColor("#D97706")


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleCustom",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.white,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "SubtitleCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#E2ECF5"),
            alignment=TA_LEFT,
        ),
        "h1": ParagraphStyle(
            "H1Custom",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "H2Custom",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=BLUE_ACCENT,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=DARK_TEXT,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13,
            textColor=DARK_TEXT,
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "CaptionCustom",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11,
            textColor=MUTED_TEXT,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=8,
        ),
        "tbl_hdr": ParagraphStyle(
            "TblHdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10.5,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "tbl_cell": ParagraphStyle(
            "TblCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.5,
            textColor=DARK_TEXT,
            alignment=TA_LEFT,
        ),
        "tbl_num": ParagraphStyle(
            "TblNum",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.5,
            textColor=DARK_TEXT,
            alignment=TA_CENTER,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=12.5,
            textColor=DARK_TEXT,
        ),
    }


def _callout_box(text: str, style: ParagraphStyle, bg=LIGHT_BLUE, border=BLUE_ACCENT) -> Table:
    tbl = Table([[Paragraph(text, style)]], colWidths=[7.1 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, border),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return tbl


def _styled_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    center_cols: set[int] | None = None,
) -> Table:
    center_cols = center_cols or set()
    data = [[Paragraph(h, styles["tbl_hdr"]) for h in headers]]
    for row in rows:
        data.append(
            [
                Paragraph(val, styles["tbl_num"] if idx in center_cols else styles["tbl_cell"])
                for idx, val in enumerate(row)
            ]
        )
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT_GRAY]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _add_page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED_TEXT)
    canvas.drawString(0.7 * inch, 0.45 * inch, "ESTra — Early Sepsis Detection Using Clinical Time-Series Data")
    canvas.drawRightString(7.8 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf(output_path: Path = PDF_PATH) -> Path:
    """Build the ESTra Sepsis & Machine Learning Models Overview PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_styles()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.65 * inch,
        title="ESTra — Sepsis, Clinical Vitals, and XGBoost / LSTM / GRU Overview",
        author="ESTra Project",
    )

    story = []

    # --- Header Banner ---
    banner = Table(
        [
            [Paragraph("ESTra: Understanding Sepsis, ICU Vitals &amp; ML Models", styles["title"])],
            [
                Paragraph(
                    "Early Sepsis Detection Using Clinical Time-Series Data (PhysioNet 2019 Cohort) — "
                    "Clinical Background, Observed Vital-Sign Dynamics, and How XGBoost, LSTM &amp; GRU Process This Data",
                    styles["subtitle"],
                )
            ],
        ],
        colWidths=[7.1 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("TOPPADDING", (0, 0), (-1, 0), 14),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 14),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # --- Section 1: What Is Sepsis? ---
    story.append(Paragraph("1. What Is Sepsis &amp; Why Early Detection Matters", styles["h1"]))
    story.append(
        Paragraph(
            "<b>Sepsis</b> is a life-threatening medical emergency defined clinically (Sepsis-3) as "
            "<b>dysregulated host response to infection causing acute organ dysfunction</b>. Rather than "
            "being a simple localized infection, sepsis triggers a systemic inflammatory cascade, widespread "
            "vasodilation, capillary leakage, impaired oxygen delivery, and cellular energy failure. Without "
            "rapid recognition, fluid resuscitation, and targeted antimicrobial therapy, sepsis can rapidly "
            "progress to septic shock and multi-organ failure (kidneys, liver, lungs, coagulation, and brain).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "In intensive care units (ICUs), subtle physiological deterioration often begins <b>hours before</b> "
            "formal clinical recognition. In the <b>ESTra</b> dataset (derived from the PhysioNet 2019 Challenge), "
            "the target label <b>SepsisLabel</b> switches from 0 to 1 starting <b>6 hours prior to clinical sepsis onset "
            "(t<sub>sepsis</sub> − 6h)</b>, framing early detection as a real-time hourly time-series prediction problem.",
            styles["body"],
        )
    )

    # Dataset Snapshot Table
    story.append(
        _styled_table(
            headers=["Dataset Split", "Patients", "Hourly Rows", "Sepsis Patients", "Sepsis Hours", "Mean / Median Stay"],
            rows=[
                ["Training Set A", "20,336", "790,215", "1,790 (8.80%)", "17,136 (2.17%)", "38.86 / 39.0 hrs"],
                ["Training Set B", "20,000", "761,995", "1,142 (5.71%)", "10,780 (1.41%)", "38.10 / 38.0 hrs"],
                ["Combined (Overall)", "40,336", "1,552,210", "2,932 (7.27%)", "27,916 (1.80%)", "38.48 / 38.0 hrs"],
            ],
            col_widths=[1.45 * inch, 0.85 * inch, 0.95 * inch, 1.25 * inch, 1.25 * inch, 1.35 * inch],
            styles=styles,
            center_cols={1, 2, 3, 4, 5},
        )
    )
    story.append(Spacer(1, 8))

    # --- Section 2: Vitals & Labs ---
    story.append(Paragraph("2. The 8 Vital Signs &amp; How They Change When Sepsis Occurs", styles["h1"]))
    story.append(
        Paragraph(
            "Across the 40 clinical predictors in ESTra (<b>8 vital signs</b>, <b>26 laboratory measurements</b>, and "
            "<b>6 demographic/ICU variables</b>), bedside vital signs provide continuous or near-continuous hourly "
            "physiological visibility (85%–90% availability for core monitors). Comparing sepsis-labelled intervals "
            "against non-sepsis ICU trajectories reveals a consistent physiological signature:",
            styles["body"],
        )
    )

    vitals_rows = [
        ["Temp (°C)", "33.84%", "37.0 (36.97)", "37.3 (37.25)", "+0.269*", "Rises (fever/inflammation); wider spread (SD 1.05 vs 0.76) reflects hypothermia in severe cases."],
        ["HR (bpm)", "90.12%", "83.0 (84.47)", "90.0 (90.79)", "+0.260*", "Increases (tachycardia) to compensate for inflammation, fever, and falling vascular tone."],
        ["Resp (/min)", "84.65%", "18.0 (18.69)", "20.0 (20.46)", "+0.229*", "Increases (tachypnea) — key early qSOFA/SIRS warning driven by acidosis &amp; respiratory stress."],
        ["MAP (mmHg)", "87.55%", "80.0 (82.44)", "78.0 (80.17)", "-0.118*", "Drops due to systemic vasodilation &amp; capillary leak; central Sepsis-3 cardiovascular marker."],
        ["DBP (mmHg)", "68.65%", "62.0 (63.86)", "60.0 (62.02)", "-0.108*", "Drops, reflecting reduced systemic vascular resistance in distributive shock."],
        ["SBP (mmHg)", "85.42%", "121.0 (123.79)", "118.0 (121.45)", "-0.080*", "Drops (qSOFA hypotension sign &le;100 mmHg), though shift is milder 6h before onset."],
        ["EtCO2 (mmHg)", "3.71%", "33.0 (32.99)", "33.0 (32.43)", "-0.070*", "Slightly lower mean; recorded only in Set B (7.56%), primarily for ventilated patients."],
        ["O2Sat (%)", "86.94%", "98.0 (97.20)", "98.0 (97.00)", "+0.002 (paired -0.273*)", "Between-patient means look similar, but drops significantly within individual sepsis patients."],
    ]
    story.append(
        _styled_table(
            headers=["Vital Sign", "Avail.", "Non-Sepsis Med (Mean)", "Sepsis Med (Mean)", "Patient r_rb", "Observed Physiological Shift in Sepsis"],
            rows=vitals_rows,
            col_widths=[0.85 * inch, 0.55 * inch, 1.05 * inch, 1.0 * inch, 0.95 * inch, 2.7 * inch],
            styles=styles,
            center_cols={1, 2, 3, 4},
        )
    )
    story.append(
        Paragraph(
            "*Statistically significant at BH-FDR &lt; 0.05 using independent patient-level Mann–Whitney U tests "
            "(or paired Wilcoxon test for O2Sat, p = 1.1e-29). Positive r_rb = higher in sepsis patients.",
            styles["caption"],
        )
    )

    vitals_img = FIGURES_DIR / "04_vital_signs_distributions.png"
    if vitals_img.is_file():
        story.append(Image(str(vitals_img), width=6.9 * inch, height=3.6 * inch, kind="proportional"))
        story.append(
            Paragraph(
                "Figure 1: Hourly vital-sign distributions comparing SepsisLabel=1 (red) vs SepsisLabel=0 (blue) in ESTra.",
                styles["caption"],
            )
        )

    story.append(PageBreak())

    # --- Section 2B: Labs & Missingness ---
    story.append(Paragraph("2.1 Laboratory Shifts &amp; Informative Missingness", styles["h2"]))
    story.append(
        Paragraph(
            "While vital signs track minute-to-minute cardiovascular and respiratory strain, laboratory markers capture "
            "<b>organ dysfunction</b>: kidney stress (<b>BUN</b> r<sub>rb</sub>=+0.285, <b>Creatinine</b> +0.213), liver injury "
            "(<b>Bilirubin_total</b> +0.267, <b>AST</b> +0.224), immune activation (<b>WBC</b> +0.183), hematologic dilution/anemia "
            "(<b>Hct</b> −0.185, <b>Hgb</b> −0.184, <b>Platelets</b> −0.123), and hypoperfusion (<b>Lactate</b>, paired r<sub>rb</sub>=−0.433). "
            "Crucially, all 26 labs have <b>&lt;18% hourly availability</b> (most 1%–9%) because clinicians order blood draws "
            "selectively when deterioration is suspected. Thus, <b>missingness itself is informative clinical context</b>.",
            styles["body"],
        )
    )

    rank_img = FIGURES_DIR / "06_variable_rankings_comparison.png"
    if rank_img.is_file():
        story.append(Image(str(rank_img), width=6.9 * inch, height=3.4 * inch, kind="proportional"))
        story.append(
            Paragraph(
                "Figure 2: Top 20 variables by patient-level sepsis association (left) and Availability vs. Effect Size (right).",
                styles["caption"],
            )
        )

    story.append(Spacer(1, 6))
    story.append(Paragraph("3. Core Machine Learning Challenges in ESTra Data", styles["h1"]))
    challenges = [
        "<b>• Severe Class Imbalance:</b> Only 1.80% of hourly rows (and 7.27% of patients) are sepsis-positive, requiring class weighting or focal/precision-recall optimization.",
        "<b>• High &amp; Structured Missingness (~70.1% overall):</b> Vitals are ~85%–90% complete, whereas labs are ~1%–17% complete. Naive zero-filling or mean imputation destroys clinical meaning.",
        "<b>• Temporal Evolution:</b> A single snapshot (e.g., HR = 95 bpm) is ambiguous; a <i>rising</i> HR combined with <i>falling</i> MAP over 6–12 hours is far more informative.",
        "<b>• Cross-Hospital Shift (Set A vs Set B):</b> Sepsis prevalence (8.80% vs 5.71%) and charting protocols (e.g., DBP 51.9% vs 86.1%; EtCO2 0% vs 7.6%) differ across hospital systems.",
    ]
    for c in challenges:
        story.append(Paragraph(c, styles["bullet"]))

    story.append(PageBreak())

    # --- Section 4: What XGBoost, LSTM, and GRU Do ---
    story.append(Paragraph("4. How XGBoost, LSTM &amp; GRU Process This Information", styles["h1"]))
    story.append(
        Paragraph(
            "Because ESTra is hourly multivariate clinical time-series data, two complementary machine learning paradigms "
            "can convert raw vital signs, sparse labs, and missingness patterns into early sepsis risk scores: "
            "<b>tree-based gradient boosting (XGBoost)</b> and <b>recurrent neural sequence models (LSTM &amp; GRU)</b>.",
            styles["body"],
        )
    )

    # 4.1 XGBoost
    story.append(Paragraph("4.1 XGBoost (eXtreme Gradient Boosting — Tabular &amp; Feature-Engineered)", styles["h2"]))
    story.append(
        Paragraph(
            "<b>What it is:</b> XGBoost builds an ensemble of hundreds of decision trees sequentially, where each new tree "
            "learns to correct the prediction errors of the previous trees. Because decision trees evaluate one feature row at "
            "a time, XGBoost does not inherently remember past hours — instead, we supply <b>engineered temporal features</b>.",
            styles["body"],
        )
    )
    xgb_points = [
        "<b>• How it uses ESTra Vitals:</b> For each patient hour <i>t</i>, we compute rolling window summaries (e.g., 6h and 12h mean, min, max, standard deviation, and slope/delta) for <b>HR, MAP, SBP, Resp, O2Sat, Temp</b>, plus physiological ratios such as Shock Index (<b>HR / SBP</b>).",
        "<b>• How it uses Sparse Labs &amp; Missingness:</b> XGBoost handles missing values (<code>NaN</code>) <b>natively</b> by learning the optimal default branch direction when a lab is missing. Adding explicit features like <i>last measured value</i>, <i>measurement count</i>, and <i>hours since last draw</i> for <b>Lactate, BUN, Creatinine, WBC, Platelets</b> lets XGBoost exploit clinician ordering behavior.",
        "<b>• How it detects Sepsis patterns:</b> Trees naturally learn non-linear multi-variable clinical thresholds — for example: <i>if 6h HR slope &gt; 0 AND MAP &lt; 72 AND WBC &gt; 12 AND ICULOS &gt; 12 &rarr; elevate sepsis risk score</i> — without requiring feature normalization.",
    ]
    for p in xgb_points:
        story.append(Paragraph(p, styles["bullet"]))

    # 4.2 LSTM
    story.append(Paragraph("4.2 LSTM (Long Short-Term Memory — Deep Sequence Modeling)", styles["h2"]))
    story.append(
        Paragraph(
            "<b>What it is:</b> An LSTM is a Recurrent Neural Network (RNN) designed specifically to read chronological sequences "
            "step by step (<i>hour 1 &rarr; hour 2 &rarr; ... &rarr; hour T</i>) without forgetting early clinical context. "
            "Unlike standard tabular models, an LSTM maintains an internal memory across time.",
            styles["body"],
        )
    )
    lstm_points = [
        "<b>• Three-Gate Memory Architecture:</b> At each ICU hour <i>t</i>, the LSTM updates a long-term <b>Cell State (C<sub>t</sub>)</b> and short-term <b>Hidden State (h<sub>t</sub>)</b> using three learned gates: (1) <b>Forget Gate</b> (discards irrelevant old noise like a transient BP cuff artifact), (2) <b>Input Gate</b> (writes important new events like a sudden fever spike or rising Lactate into memory), and (3) <b>Output Gate</b> (produces the sepsis probability for hour <i>t</i>).",
        "<b>• How it uses ESTra Vitals &amp; Labs:</b> Instead of manually crafting rolling slopes, the LSTM consumes the raw standardized hourly vector (40 predictors) concatenated with <b>binary missingness mask flags</b> and <b>time-decay intervals (&Delta;t)</b>. It automatically learns multi-hour trajectories (e.g., gradual tachycardia + progressive hypotension + rising BUN over 24 hours).",
        "<b>• Preprocessing requirement:</b> Unlike XGBoost, LSTMs cannot ingest raw <code>NaN</code> values or unscaled units (e.g., Platelets ~200 vs pH ~7.4); they require imputation (e.g., forward-fill + mask) and normalization fitted strictly on training folds.",
    ]
    for p in lstm_points:
        story.append(Paragraph(p, styles["bullet"]))

    # 4.3 GRU
    story.append(Paragraph("4.3 GRU (Gated Recurrent Unit — Streamlined Sequence Modeling)", styles["h2"]))
    story.append(
        Paragraph(
            "<b>What it is:</b> A GRU is a streamlined, lighter variant of the LSTM that merges the cell state and hidden state "
            "into a single state vector <b>h<sub>t</sub></b> and uses <b>two gates</b> instead of three: an <b>Update Gate</b> "
            "(decides how much historical ICU trajectory to retain vs overwrite) and a <b>Reset Gate</b> (decides how much past "
            "context to ignore when an acute physiological shift happens).",
            styles["body"],
        )
    )
    gru_points = [
        "<b>• How it compares to LSTM on ESTra:</b> Because ESTra patient stays have a median length of <b>38 hours</b> (short-to-medium sequences), GRUs often match LSTM accuracy while using ~25% fewer parameters, training faster, and risking less overfitting on sparse lab inputs.",
        "<b>• Shared Sequence Strengths:</b> Like LSTM, a GRU learns temporal ordering end-to-end from hour-by-hour vitals and lab masks, making it well suited for capturing dynamic trends preceding <i>t<sub>sepsis</sub> − 6h</i>.",
    ]
    for p in gru_points:
        story.append(Paragraph(p, styles["bullet"]))

    story.append(PageBreak())

    # --- Section 5: Comparison Table & Roadmap ---
    story.append(Paragraph("5. Model Comparison &amp; Recommended ESTra Pipeline", styles["h1"]))
    comp_rows = [
        ["Input Format", "2D tabular rows + engineered rolling/lag features", "3D time-series tensors (patients × hours × features)", "3D time-series tensors (patients × hours × features)"],
        ["Missing Values", "Native NaN handling + missingness indicators", "Requires imputation + binary missing mask / Δt", "Requires imputation + binary missing mask / Δt"],
        ["Scaling Needed", "No (tree splits are scale-invariant)", "Yes (standardization / robust scaling required)", "Yes (standardization / robust scaling required)"],
        ["Temporal Learning", "Indirect via hand-crafted windows (6h/12h/24h)", "Direct via 3 gates + Cell State (long memory)", "Direct via 2 gates + Hidden State (faster memory)"],
        ["Training Speed &amp; Tuning", "Very fast on 1.55M rows; strong tabular baseline", "Slower; more parameters &amp; padding overhead", "Faster &amp; lighter than LSTM; less overfitting"],
        ["Interpretability", "High (SHAP values / feature importance)", "Moderate (attention weights / integrated gradients)", "Moderate (attention weights / integrated gradients)"],
    ]
    story.append(
        _styled_table(
            headers=["Dimension", "XGBoost", "LSTM", "GRU"],
            rows=comp_rows,
            col_widths=[1.25 * inch, 1.95 * inch, 1.95 * inch, 1.95 * inch],
            styles=styles,
            center_cols=set(),
        )
    )
    story.append(Spacer(1, 10))

    story.append(
        _callout_box(
            "<b>Recommended Modeling Strategy for ESTra:</b><br/>"
            "1. <b>Feature Engineering Baseline (XGBoost):</b> Build temporal rolling features (mean, min, max, slope) on high-availability vitals "
            "(HR, MAP, SBP, Resp, O2Sat) plus time-since-last-lab &amp; last-value carry-forward for key labs (BUN, Creatinine, WBC, Platelets, Lactate, Bilirubin).<br/>"
            "2. <b>Sequence Modeling (GRU / LSTM):</b> Train GRU and LSTM sequence models using hourly vitals + missingness masks + time-delta features to capture complex multi-hour deterioration.<br/>"
            "3. <b>Cross-Hospital Validation &amp; Note:</b> Evaluate both Set A &rarr; Set B generalization and patient-level AUROC/AUPRC &amp; PhysioNet Utility Score. "
            "<i>Disclaimer: All findings summarized here reflect retrospective exploratory statistics on ESTra; models have not yet been trained or clinically validated.</i>",
            styles["callout"],
            bg=ALERT_BG,
            border=ALERT_BORDER,
        )
    )

    doc.build(story, onFirstPage=_add_page_footer, onLaterPages=_add_page_footer)
    return output_path


if __name__ == "__main__":
    out = generate_pdf()
    print(f"Generated PDF: {out}")
