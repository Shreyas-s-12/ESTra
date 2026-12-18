"""Clinical Variable Trends (Tab 3) & 12-Hour Historical Timeline (Tab 4) UI modules."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from backend.clinical_trends import PRIORITY_TREND_VARIABLES, compute_variable_trends
from backend.hourly_explainability import analyze_last_12_hours_explainability
from backend.plain_language_explainer import explain_12hour_plain, explain_clinical_trends_panel
from backend.time_window_analysis import analyze_12hour_window, analyze_deterioration_and_risk
from config import CLINICAL_COLUMNS, THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.explanation_panel import PlainExplanationPanel
from ui.theme.components import TelemetryBanner
from ui.theme.light_theme import apply_panel_shadow


class ClinicalTrendsWidget(QWidget):
    """Synchronized multi-variable hourly clinical trend charts (separate Y-axes per unit) and stats."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pred_res: Optional[Dict[str, Any]] = None
        self._trends: Dict[str, Any] = {}
        self._selected_hour: Optional[int] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_panel_shadow(ctrl)
        cl = QHBoxLayout(ctrl)
        cl.setContentsMargins(12, 8, 12, 8)
        cl.setSpacing(8)

        all_vars = PRIORITY_TREND_VARIABLES + [c for c in CLINICAL_COLUMNS if c not in PRIORITY_TREND_VARIABLES]
        self.v1_combo = QComboBox()
        self.v1_combo.addItems(all_vars)
        self.v1_combo.setCurrentText("HR")
        self.v2_combo = QComboBox()
        self.v2_combo.addItems(["None"] + all_vars)
        self.v2_combo.setCurrentText("MAP")
        self.v3_combo = QComboBox()
        self.v3_combo.addItems(["None"] + all_vars)
        self.v3_combo.setCurrentText("O2Sat")
        self.v4_combo = QComboBox()
        self.v4_combo.addItems(["None"] + all_vars)
        self.v4_combo.setCurrentText("Resp")

        for lbl, cb in (("Slot 1:", self.v1_combo), ("Slot 2:", self.v2_combo), ("Slot 3:", self.v3_combo), ("Slot 4:", self.v4_combo)):
            cl.addWidget(QLabel(lbl))
            cb.currentTextChanged.connect(self._render)
            cl.addWidget(cb)

        self.preset_labs_btn = QPushButton("Preset: Labs (Lactate, WBC, Creatinine, Bili)")
        self.preset_labs_btn.clicked.connect(self._apply_lab_preset)
        self.preset_bp_btn = QPushButton("Preset: Blood Pressure (MAP, SBP, DBP)")
        self.preset_bp_btn.clicked.connect(self._apply_bp_preset)
        self.preset_vitals_btn = QPushButton("Preset: Core Vitals")
        self.preset_vitals_btn.clicked.connect(self._apply_vital_preset)
        cl.addStretch()
        cl.addWidget(self.preset_vitals_btn)
        cl.addWidget(self.preset_bp_btn)
        cl.addWidget(self.preset_labs_btn)
        root.addWidget(ctrl)

        self.chart = ChartWidget((10.5, 4.3))
        self.chart.setMinimumHeight(310)
        root.addWidget(self.chart, 2)

        self.trends_expl_panel = PlainExplanationPanel(why_title="Why should I care?")
        root.addWidget(self.trends_expl_panel)

        bot = QSplitter()
        self.stats_model = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.stats_table = DataTableView()
        self.stats_table.setModel(self.stats_model)
        self.stats_table.setMinimumHeight(175)
        bot.addWidget(self.stats_table)

        self.expl_box = QTextEdit()
        self.expl_box.setReadOnly(True)
        self.expl_box.setMinimumHeight(175)
        self.expl_box.setStyleSheet(
            f"background-color: {THEME_COLORS['bg_card_alt']}; border: 1px solid {THEME_COLORS['border']}; font-size: 9pt;"
        )
        bot.addWidget(self.expl_box)
        bot.setSizes([560, 520])
        root.addWidget(bot, 1)

    def _apply_vital_preset(self) -> None:
        for cb, v in ((self.v1_combo, "HR"), (self.v2_combo, "MAP"), (self.v3_combo, "O2Sat"), (self.v4_combo, "Resp")):
            cb.blockSignals(True)
            cb.setCurrentText(v)
            cb.blockSignals(False)
        self._render()

    def _apply_lab_preset(self) -> None:
        for cb, v in ((self.v1_combo, "Lactate"), (self.v2_combo, "WBC"), (self.v3_combo, "Creatinine"), (self.v4_combo, "Bilirubin_total")):
            cb.blockSignals(True)
            cb.setCurrentText(v)
            cb.blockSignals(False)
        self._render()

    def _apply_bp_preset(self) -> None:
        for cb, v in ((self.v1_combo, "MAP"), (self.v2_combo, "SBP"), (self.v3_combo, "DBP"), (self.v4_combo, "HR")):
            cb.blockSignals(True)
            cb.setCurrentText(v)
            cb.blockSignals(False)
        self._render()

    def set_selected_hour(self, hour: Optional[int]) -> None:
        """Highlight the selected ICU hour across all trend charts."""
        self._selected_hour = int(hour) if hour is not None else None
        if self._pred_res is not None:
            self._render()

    def update_patient(self, pred_res: Dict[str, Any], selected_hour: Optional[int] = None) -> Dict[str, Any]:
        self._pred_res = pred_res
        self._selected_hour = int(selected_hour) if selected_hour is not None else self._selected_hour
        self._trends = compute_variable_trends(pred_res["patient_df"], PRIORITY_TREND_VARIABLES + [c for c in CLINICAL_COLUMNS if c not in PRIORITY_TREND_VARIABLES])
        self._render()
        return self._trends

    def _render(self) -> None:
        if self._pred_res is None:
            return
        df = self._pred_res["patient_df"]
        selected = []
        for cb in (self.v1_combo, self.v2_combo, self.v3_combo, self.v4_combo):
            txt = cb.currentText()
            if txt != "None" and txt not in selected:
                selected.append(txt)
        if not selected:
            selected = ["HR"]

        # Separate stacked axes (never mix unrelated units on one scale!)
        axes = self.chart.clear_and_get_axes(len(selected), 1)
        if len(selected) == 1:
            axes = [axes]
        palette = [THEME_COLORS["primary"], THEME_COLORS["cyan"], THEME_COLORS["success"], THEME_COLORS["warning"]]

        sep_mask = df["SepsisLabel"].to_numpy() == 1 if "SepsisLabel" in df.columns else None
        sep_hrs = df.loc[sep_mask, "Hour"] if sep_mask is not None and sep_mask.any() else None

        for idx, (ax, var) in enumerate(zip(axes, selected)):
            t = self._trends.get(var)
            if t and t["available"]:
                ax.plot(t["hours"], t["values"], marker="o", markersize=3.5, linewidth=1.8, color=palette[idx % len(palette)], label=f"{t['full_name']} ({t['unit']})")
                ChartWidget.style_legend(ax, loc="upper left", fontsize=8.0)
            else:
                ax.text(0.5, 0.5, f"{var}: No measurements recorded for {self._pred_res['patient_id']}", transform=ax.transAxes, ha="center", va="center", color=THEME_COLORS["text_muted"])
            if sep_hrs is not None:
                ax.axvspan(int(sep_hrs.min()), int(sep_hrs.max()), color=THEME_COLORS["danger"], alpha=0.10)
            if self._selected_hour is not None:
                ax.axvline(self._selected_hour, color="#0891B2", linestyle=":", linewidth=1.6, zorder=4)
                if t and t["available"] and self._selected_hour in t["hours"]:
                    hi_pos = t["hours"].index(self._selected_hour)
                    ax.scatter([self._selected_hour], [t["values"][hi_pos]], color="#0F172A", s=42, zorder=5)
            ax.set_ylabel(f"{var}\n({t['unit']})" if t and t["unit"] else var, fontsize=8.5)

        axes[0].set_title(f"Synchronized Clinical Variable Trends (Separate Unit Axes) — {self._pred_res['patient_id']}")
        axes[-1].set_xlabel("ICU Hour")
        self.chart.draw()

        # Build plain-language panel below chart + table + per-variable plain explanations
        plain_panel = explain_clinical_trends_panel(df, selected, self._trends)
        self.trends_expl_panel.set_explanation(
            plain_panel["what_am_i_looking_at"],
            plain_panel["what_happened"],
            plain_panel["why_does_it_matter"],
            plain_panel["advanced_details"],
        )

        show_vars = list(dict.fromkeys(selected + PRIORITY_TREND_VARIABLES))
        rows: List[Dict[str, Any]] = []
        expl_lines: List[str] = ["PLAIN-ENGLISH EXPLANATION FOR EACH MEASUREMENT:", ""]
        per_var_plain = plain_panel.get("per_variable", {})
        for v in show_vars:
            t = self._trends.get(v)
            if not t:
                continue
            rows.append(
                {
                    "Variable": t["variable"],
                    "Full Name": t["full_name"],
                    "System": t["system"],
                    "Unit": t["unit"],
                    "Avail/Tot": f"{t['n_available']}/{t['n_total']}",
                    "Missing %": f"{t['missing_pct']:.1f}%",
                    "Initial": t["initial"] if t["available"] else "N/A",
                    "Latest": t["latest"] if t["available"] else "N/A",
                    "Min": t["min"] if t["available"] else "N/A",
                    "Max": t["max"] if t["available"] else "N/A",
                    "Mean±SD": f"{t['mean']}±{t['std']}" if t["available"] else "N/A",
                    "Abs Change": t["abs_change"] if t["available"] else "N/A",
                    "% Change": f"{t['pct_change']:+.1f}%" if t["pct_change"] is not None else "N/A",
                    "Direction": t["direction"],
                }
            )
            if v in per_var_plain:
                ex = per_var_plain[v]
                expl_lines.append(
                    f"• {ex['plain_name']}: {ex['what_happened']} {ex['why_should_i_care']}"
                )

        self.stats_model.set_dataframe(pd.DataFrame(rows))
        self.expl_box.setPlainText("\n\n".join(expl_lines))


class TwelveHourTimelineWidget(QWidget):
    """Dedicated 12-hour historical ICU window inspector + plain-language progression breakdown."""

    window_updated = pyqtSignal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pred_res: Optional[Dict[str, Any]] = None
        self._var_trends: Dict[str, Any] = {}
        self._last_window: Optional[Dict[str, Any]] = None
        self._last_12_xai: Optional[Dict[str, Any]] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        self.scope_banner = TelemetryBanner(
            "Historical 12-Hour Observation Analysis: Evaluates past/current ICU observations scored by XGBoost at each hour. "
            "Does NOT claim a future 12-hour forecast.",
            kind="info",
        )
        root.addWidget(self.scope_banner)

        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_panel_shadow(ctrl)
        cl = QHBoxLayout(ctrl)
        cl.setContentsMargins(12, 8, 12, 8)
        cl.setSpacing(8)

        cl.addWidget(QLabel("Window Selection:"))
        self.win_mode_combo = QComboBox()
        self.win_mode_combo.addItems([
            "Last 12 Observed Hours",
            "Relative to First SepsisLabel=1",
            "Custom 12-Hour Historical Window",
        ])
        self.win_mode_combo.currentTextChanged.connect(self._on_mode_changed)
        cl.addWidget(self.win_mode_combo)

        cl.addWidget(QLabel("Start Hour:"))
        self.start_spin = QSpinBox()
        self.start_spin.setRange(1, 500)
        self.start_spin.setValue(1)
        self.start_spin.setEnabled(False)
        cl.addWidget(self.start_spin)

        self.apply_btn = QPushButton("Analyse 12-Hour Window")
        self.apply_btn.setObjectName("PrimaryBtn")
        self.apply_btn.clicked.connect(self._recompute)
        cl.addWidget(self.apply_btn)
        cl.addStretch()
        root.addWidget(ctrl)

        self.win_chart = ChartWidget((10.5, 3.3))
        self.win_chart.setMinimumHeight(235)
        root.addWidget(self.win_chart)

        self.win_expl_panel = PlainExplanationPanel(why_title="Why does it matter?")
        root.addWidget(self.win_expl_panel)

        bot = QSplitter()
        self.win_model = PandasTableModel(highlight_missing=True, highlight_sepsis=True)
        self.win_table = DataTableView()
        self.win_table.setModel(self.win_model)
        self.win_table.setMinimumHeight(195)
        bot.addWidget(self.win_table)

        self.summary_box = QTextEdit()
        self.summary_box.setReadOnly(True)
        self.summary_box.setMinimumHeight(195)
        self.summary_box.setStyleSheet(
            f"background-color: {THEME_COLORS['bg_card_alt']}; border: 1px solid {THEME_COLORS['border']}; font-size: 9.2pt;"
        )
        bot.addWidget(self.summary_box)
        bot.setSizes([610, 470])
        root.addWidget(bot, 1)

    def _on_mode_changed(self, txt: str) -> None:
        self.start_spin.setEnabled("Custom" in txt)
        if self._pred_res is not None:
            self._recompute()

    def update_patient(self, pred_res: Dict[str, Any], var_trends: Dict[str, Any]) -> Dict[str, Any]:
        self._pred_res = pred_res
        self._var_trends = var_trends
        self._last_12_xai = None
        max_hr = int(pred_res["patient_df"]["Hour"].max())
        self.start_spin.setRange(1, max(1, max_hr))
        self.start_spin.setValue(max(1, max_hr - 11))
        return self._recompute()

    def set_explainability_bundle(self, bundle: Dict[str, Any]) -> None:
        """Attach per-hour SHAP + previous-hour diffs for the Last 12 Observed Hours view."""
        self._last_12_xai = analyze_last_12_hours_explainability(bundle)
        if self._pred_res is not None and "Last 12" in self.win_mode_combo.currentText():
            self._recompute()

    def _recompute(self) -> Dict[str, Any]:
        if self._pred_res is None:
            return {}
        txt = self.win_mode_combo.currentText()
        mode = "sepsis_onset" if "SepsisLabel=1" in txt else ("custom" if "Custom" in txt else "last_12")
        w = analyze_12hour_window(self._pred_res, window_mode=mode, custom_start_hour=self.start_spin.value())
        risk = analyze_deterioration_and_risk(self._pred_res, w, self._var_trends)
        self._last_window = w

        if mode == "last_12" and self._last_12_xai is not None:
            self.win_model.set_dataframe(self._last_12_xai["last_12_df"])
        else:
            self.win_model.set_dataframe(w["table_df"])
        self._render_chart(w)

        plain_12 = explain_12hour_plain(self._pred_res, w)
        xai_extra = ""
        if self._last_12_xai is not None:
            xai_extra = "\n\nLAST 12 OBSERVED HOURS — SHAP & HOUR-TO-HOUR EXPLAINABILITY:\n" + self._last_12_xai["summary_text"]
        tech_details = "\n".join([
            plain_12["advanced_details"],
            f"Model Band: {risk['model_band']} | Label Consistency: {risk['uncertainty_note']}",
            f"Data Limitation: {risk['data_quality_limitations']}",
        ]) + xai_extra
        self.win_expl_panel.set_explanation(
            plain_12["what_am_i_looking_at"],
            plain_12["what_happened"] + (f"\n\n{self._last_12_xai['summary_text']}" if self._last_12_xai else ""),
            plain_12["why_does_it_matter"],
            tech_details,
        )

        self.summary_box.setPlainText(
            f"HOW READINGS CHANGED (HOURS {w['start_hour']}–{w['end_hour']})\n\n"
            + plain_12["periods_text"]
            + xai_extra
            + "\n\nNote: Hours without measurements are left blank rather than guessed."
        )
        self.window_updated.emit(w)
        return w

    def _render_chart(self, w: Dict[str, Any]) -> None:
        df = w["table_df"]
        axes = self.win_chart.clear_and_get_axes(1, 3)
        hrs = df["Hour"].to_numpy()

        axes[0].plot(hrs, df["PredictedProbability"], marker="o", color=THEME_COLORS["primary"], linewidth=2.0, label="Prob")
        axes[0].axhline(self._pred_res["threshold"], color=THEME_COLORS["warning"], linestyle="--", linewidth=1.2, label="Threshold")
        axes[0].set_ylim(-0.03, 1.05)
        axes[0].set_title(f"Probability ({w['start_hour']}–{w['end_hour']}h)")
        axes[0].set_xlabel("ICU Hour")
        ChartWidget.style_legend(axes[0], loc="upper left", fontsize=7.5)

        if "HR" in df.columns and df["HR"].notna().any():
            sub_hr = df[["Hour", "HR"]].dropna()
            axes[1].plot(sub_hr["Hour"], sub_hr["HR"], marker="o", color=THEME_COLORS["danger"], linewidth=1.8)
        axes[1].set_title("Heart Rate (bpm)")
        axes[1].set_xlabel("ICU Hour")

        if "MAP" in df.columns and df["MAP"].notna().any():
            sub_map = df[["Hour", "MAP"]].dropna()
            axes[2].plot(sub_map["Hour"], sub_map["MAP"], marker="s", color=THEME_COLORS["cyan"], linewidth=1.8)
        axes[2].set_title("Mean Arterial Pressure (mm Hg)")
        axes[2].set_xlabel("ICU Hour")
        self.win_chart.draw()
