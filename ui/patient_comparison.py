"""Patient Comparison workspace (Two Sepsis, Sepsis vs Non-Sepsis, Aligned Trajectories)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from backend.dataset_manager import filter_patient_index
from backend.patient_comparison import compare_patients
from backend.plain_language_explainer import explain_comparison_plain
from backend.utils import WorkerThread
from backend.xgboost_model import get_centralized_model_status
from config import THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.explanation_panel import ComparisonExplanationPanel
from ui.theme.components import TelemetryBanner
from ui.theme.light_theme import apply_panel_shadow


class PatientComparisonWidget(QWidget):
    """Side-by-side quantitative and visual comparison between two ESTra patients."""

    comparison_completed = pyqtSignal(dict)
    status_message = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[WorkerThread] = None
        self._last_comp: Optional[Dict[str, Any]] = None
        self._threshold: float = 0.50
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Patient 1 & 2 Controls Card
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_panel_shadow(ctrl)
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.setSpacing(8)

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(QLabel("Patient 1 Dataset:"))
        self.ds1_combo = QComboBox()
        self.ds1_combo.addItems(["Training Set A", "Training Set B"])
        r1.addWidget(self.ds1_combo)
        r1.addWidget(QLabel("ID:"))
        self.pid1_edit = QLineEdit("p000009")
        self.pid1_edit.setFixedWidth(105)
        r1.addWidget(self.pid1_edit)
        self.flt1_combo = QComboBox()
        self.flt1_combo.addItems(["All", "Sepsis", "Non-Sepsis"])
        r1.addWidget(self.flt1_combo)

        r1.addSpacing(14)
        r1.addWidget(QLabel("Patient 2 Dataset:"))
        self.ds2_combo = QComboBox()
        self.ds2_combo.addItems(["Training Set A", "Training Set B"])
        r1.addWidget(self.ds2_combo)
        r1.addWidget(QLabel("ID:"))
        self.pid2_edit = QLineEdit("p017494")
        self.pid2_edit.setFixedWidth(105)
        r1.addWidget(self.pid2_edit)
        self.flt2_combo = QComboBox()
        self.flt2_combo.addItems(["All", "Sepsis", "Non-Sepsis"])
        r1.addWidget(self.flt2_combo)
        r1.addStretch()
        cl.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        self.run_comp_btn = QPushButton("Compare Selected Patients")
        self.run_comp_btn.setObjectName("PrimaryBtn")
        self.run_comp_btn.clicked.connect(self.run_comparison)
        r2.addWidget(self.run_comp_btn)

        self.two_sep_btn = QPushButton("Compare Two Sepsis Patients")
        self.two_sep_btn.clicked.connect(lambda: self._quick_pick_and_compare(True, True))
        self.sep_non_btn = QPushButton("Compare Sepsis vs Non-Sepsis")
        self.sep_non_btn.clicked.connect(lambda: self._quick_pick_and_compare(True, False))
        self.two_non_btn = QPushButton("Compare Two Non-Sepsis Patients")
        self.two_non_btn.clicked.connect(lambda: self._quick_pick_and_compare(False, False))
        for b in (self.two_sep_btn, self.sep_non_btn, self.two_non_btn):
            r2.addWidget(b)
        r2.addStretch()
        cl.addLayout(r2)
        root.addWidget(ctrl)

        self.align_banner = TelemetryBanner(
            "Select Patient 1 and Patient 2 (or click a preset comparison button) to compare actual records and predictions.",
            kind="info",
        )
        root.addWidget(self.align_banner)

        # Workspace Tabs inside Comparison
        tabs = QTabWidget()

        # Sub-tab A: Plain-Language Overview, Side-by-Side Table & Collapsible Advanced Math
        tab_ov = QWidget()
        ov_lay = QVBoxLayout(tab_ov)
        ov_lay.setContentsMargins(8, 8, 8, 8)
        ov_lay.setSpacing(8)

        self.overview_comp_panel = ComparisonExplanationPanel()
        ov_lay.addWidget(self.overview_comp_panel)

        split = QSplitter()
        left_box = QWidget()
        ll = QVBoxLayout(left_box)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)
        ll.addWidget(QLabel("Side-by-Side Patient Overview"))
        self.overview_model = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.overview_table = DataTableView()
        self.overview_table.setModel(self.overview_model)
        self.overview_table.setMinimumHeight(230)
        ll.addWidget(self.overview_table)

        right_box = QWidget()
        rl = QVBoxLayout(right_box)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        rl.addWidget(QLabel("Plain-Language Clinical Variable Comparison (All Available Measurements)"))
        self.findings_box = QTextEdit()
        self.findings_box.setReadOnly(True)
        self.findings_box.setMinimumHeight(230)
        self.findings_box.setStyleSheet(
            f"background-color: {THEME_COLORS['bg_card_alt']}; border: 1px solid {THEME_COLORS['border']}; font-size: 9.5pt;"
        )
        rl.addWidget(self.findings_box)

        split.addWidget(left_box)
        split.addWidget(right_box)
        split.setSizes([470, 630])
        ov_lay.addWidget(split, 2)

        # Collapsible Advanced Technical Similarity Matrix
        adv_bar = QHBoxLayout()
        self.sim_adv_btn = QPushButton("▸ Advanced Details (Similarity Math Table & Alignment Formulas)")
        self.sim_adv_btn.setCheckable(True)
        self.sim_adv_btn.setChecked(False)
        self.sim_adv_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #475569; font-size: 11px; font-weight: 600; text-align: left; }"
            "QPushButton:hover { color: #2563EB; }"
        )
        self.sim_adv_btn.toggled.connect(self._toggle_sim_table)
        adv_bar.addWidget(self.sim_adv_btn)
        adv_bar.addStretch()
        ov_lay.addLayout(adv_bar)

        self.sim_model = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.sim_table = DataTableView()
        self.sim_table.setModel(self.sim_model)
        self.sim_table.setMinimumHeight(200)
        self.sim_table.setVisible(False)
        ov_lay.addWidget(self.sim_table)
        tabs.addTab(tab_ov, "Overview && Plain Comparison")

        # Sub-tab B: Probability, HR & MAP Comparison
        tab_vitals1 = QWidget()
        v1_lay = QVBoxLayout(tab_vitals1)
        v1_lay.setContentsMargins(8, 8, 8, 8)
        v1_lay.setSpacing(8)
        self.chart_prob_hr_map = ChartWidget((10.5, 5.0))
        self.chart_prob_hr_map.setMinimumHeight(380)
        v1_lay.addWidget(self.chart_prob_hr_map)
        self.prob_hr_map_panel = ComparisonExplanationPanel()
        v1_lay.addWidget(self.prob_hr_map_panel)
        tabs.addTab(tab_vitals1, "Probability, HR && MAP Charts")

        # Sub-tab C: O2Sat, Resp & Lactate Comparison
        tab_vitals2 = QWidget()
        v2_lay = QVBoxLayout(tab_vitals2)
        v2_lay.setContentsMargins(8, 8, 8, 8)
        v2_lay.setSpacing(8)
        self.chart_o2_resp_lac = ChartWidget((10.5, 5.0))
        self.chart_o2_resp_lac.setMinimumHeight(380)
        v2_lay.addWidget(self.chart_o2_resp_lac)
        self.o2_resp_lac_panel = ComparisonExplanationPanel()
        v2_lay.addWidget(self.o2_resp_lac_panel)
        tabs.addTab(tab_vitals2, "O2Sat, Resp && Lactate Charts")

        # Sub-tab D: Top-10 SHAP, 12-Hour & Organ System Comparison
        tab_xai = QWidget()
        xai_lay = QVBoxLayout(tab_xai)
        xai_lay.setContentsMargins(8, 8, 8, 8)
        xai_lay.setSpacing(8)
        self.chart_shap_org = ChartWidget((10.5, 4.6))
        self.chart_shap_org.setMinimumHeight(360)
        xai_lay.addWidget(self.chart_shap_org)
        self.shap_org_panel = ComparisonExplanationPanel()
        xai_lay.addWidget(self.shap_org_panel)
        tabs.addTab(tab_xai, "SHAP, 12h && Organ Signal Comparison")

        root.addWidget(tabs, 1)

    def _toggle_sim_table(self, checked: bool) -> None:
        self.sim_table.setVisible(checked)
        self.sim_adv_btn.setText(
            "▾ Hide Advanced Details (Similarity Math Table & Alignment Formulas)"
            if checked
            else "▸ Advanced Details (Similarity Math Table & Alignment Formulas)"
        )

    def sync_patient1(self, dataset_name: str, patient_id: str, threshold: float) -> None:
        """Keep Patient 1 in sync with the main Patient Prediction workspace."""
        self.ds1_combo.setCurrentText(dataset_name)
        self.pid1_edit.setText(patient_id)
        self._threshold = float(threshold)

    def set_threshold(self, threshold: float) -> None:
        self._threshold = float(threshold)

    def _pick_id_from_filter(self, ds: str, sepsis_opt: str, exclude_id: str = "") -> str:
        flt = "Sepsis-Positive" if sepsis_opt == "Sepsis" else ("Non-Sepsis" if sepsis_opt == "Non-Sepsis" else "All")
        df = filter_patient_index(ds, sepsis_filter=flt)
        if exclude_id:
            df = df[df["patient_id"] != exclude_id]
        if df.empty:
            raise FileNotFoundError(f"No matching '{flt}' patient found in {ds}.")
        # Prefer patients with >= 20 hours for meaningful clinical comparisons
        rich = df[df["observations"] >= 20] if "observations" in df.columns else df
        pool = rich if not rich.empty else df
        return str(pool.sample(n=1).iloc[0]["patient_id"])

    def _quick_pick_and_compare(self, p1_sep: bool, p2_sep: bool) -> None:
        try:
            self.flt1_combo.setCurrentText("Sepsis" if p1_sep else "Non-Sepsis")
            self.flt2_combo.setCurrentText("Sepsis" if p2_sep else "Non-Sepsis")
            ds1 = self.ds1_combo.currentText()
            ds2 = self.ds2_combo.currentText()
            cur_p1 = self.pid1_edit.text().strip()
            # Keep Patient 1 if user wants Sepsis vs Non-Sepsis and p000009 is already valid sepsis+ when applicable
            id1 = cur_p1 if cur_p1 and p1_sep and cur_p1 == "p000009" else self._pick_id_from_filter(ds1, self.flt1_combo.currentText())
            id2 = self._pick_id_from_filter(ds2, self.flt2_combo.currentText(), exclude_id=id1)
            self.pid1_edit.setText(id1)
            self.pid2_edit.setText(id2)
            self.run_comparison()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Patient Selection Error", str(exc))

    def run_comparison(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        ms = get_centralized_model_status()
        if not ms["verified"]:
            QMessageBox.warning(self, ms["status"], f"Cannot run comparison ({ms['status']}):\n{ms['detail']}")
            return

        ds1, p1 = self.ds1_combo.currentText(), self.pid1_edit.text().strip()
        ds2, p2 = self.ds2_combo.currentText(), self.pid2_edit.text().strip()
        if not p1 or not p2:
            QMessageBox.information(self, "Patient IDs Required", "Enter both Patient 1 ID and Patient 2 ID.")
            return

        self.run_comp_btn.setEnabled(False)
        self.status_message.emit(f"Comparing {p1} ({ds1}) vs {p2} ({ds2}) with SHAP...")
        self._worker = WorkerThread(
            compare_patients, ds1, p1, ds2, p2, threshold=self._threshold, compute_shap=True
        )
        self._worker.finished_result.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_failed(self, err: str) -> None:
        self.run_comp_btn.setEnabled(True)
        first = err.strip().splitlines()[0]
        QMessageBox.warning(self, "Comparison Error", f"{first}\n\nFull traceback logged in logs/estra_errors.log.")

    def _on_finished(self, comp: Dict[str, Any]) -> None:
        self.run_comp_btn.setEnabled(True)
        self._last_comp = comp

        p1 = comp["patient1"]["pred"]
        p2 = comp["patient2"]["pred"]
        rts = comp["risk_trajectory_similarity"]
        self.align_banner.set_message(
            f"Comparing {p1['patient_id']} vs {p2['patient_id']} ({comp['cohort_mode']}) over {rts['common_hours']} shared hours",
            "info",
        )

        self.overview_model.set_dataframe(comp["overview_df"])
        self.sim_model.set_dataframe(comp["similarity_df"])

        plain_cmp = explain_comparison_plain(comp)
        ov_c = plain_cmp["overview_card"]
        self.overview_comp_panel.set_comparison(
            ov_c["patient_1"],
            ov_c["patient_2"],
            ov_c["main_difference"],
            ov_c["what_should_i_understand"],
            ov_c["advanced_details"],
        )

        c1 = plain_cmp["chart_prob_hr_map_card"]
        self.prob_hr_map_panel.set_comparison(
            c1["patient_1"], c1["patient_2"], c1["main_difference"], c1["what_should_i_understand"], c1["advanced_details"]
        )
        c2 = plain_cmp["chart_o2_resp_lac_card"]
        self.o2_resp_lac_panel.set_comparison(
            c2["patient_1"], c2["patient_2"], c2["main_difference"], c2["what_should_i_understand"], c2["advanced_details"]
        )
        c3 = plain_cmp["chart_shap_org_card"]
        self.shap_org_panel.set_comparison(
            c3["patient_1"], c3["patient_2"], c3["main_difference"], c3["what_should_i_understand"], c3["advanced_details"]
        )

        self.findings_box.setPlainText(plain_cmp["all_variables_narrative"])

        self._render_charts(comp)
        self.comparison_completed.emit(comp)
        self.status_message.emit(f"Comparison complete: {p1['patient_id']} vs {p2['patient_id']}.")

    def _render_charts(self, comp: Dict[str, Any]) -> None:
        p1_id = comp["patient1"]["pred"]["patient_id"]
        p2_id = comp["patient2"]["pred"]["patient_id"]
        a1 = comp["aligned"]["df1_aligned"]
        a2 = comp["aligned"]["df2_aligned"]
        xlab = comp["aligned"]["x_label"]

        # 1. Probability + HR + MAP
        axes1 = self.chart_prob_hr_map.clear_and_get_axes(3, 1)
        ax_p, ax_hr, ax_map = axes1[0], axes1[1], axes1[2]

        ax_p.plot(a1["AlignedHour"], a1["PredictedProbability"], color=THEME_COLORS["primary"], linewidth=2.0, label=f"{p1_id} Prob")
        ax_p.plot(a2["AlignedHour"], a2["PredictedProbability"], color=THEME_COLORS["danger"], linewidth=2.0, label=f"{p2_id} Prob")
        ax_p.axhline(comp["threshold"], color=THEME_COLORS["warning"], linestyle="--", linewidth=1.2, label=f"Threshold ({comp['threshold']:.2f})")
        ax_p.set_ylim(-0.03, 1.05)
        ax_p.set_ylabel("Predicted Prob")
        ax_p.set_title(f"Aligned Probability, Heart Rate & MAP Comparison ({comp['aligned']['method']})")
        ChartWidget.style_legend(ax_p, loc="upper left", fontsize=8.0)

        for ax, var, unit in ((ax_hr, "HR", "HR (bpm)"), (ax_map, "MAP", "MAP (mm Hg)")):
            if var in a1.columns:
                s1 = a1[["AlignedHour", var]].dropna()
                if not s1.empty:
                    ax.plot(s1["AlignedHour"], s1[var], marker="o", markersize=3, linewidth=1.7, color=THEME_COLORS["primary"], label=f"{p1_id} {var}")
            if var in a2.columns:
                s2 = a2[["AlignedHour", var]].dropna()
                if not s2.empty:
                    ax.plot(s2["AlignedHour"], s2[var], marker="s", markersize=3, linewidth=1.7, color=THEME_COLORS["danger"], label=f"{p2_id} {var}")
            ax.set_ylabel(unit)
            ChartWidget.style_legend(ax, loc="upper left", fontsize=8.0)
        ax_map.set_xlabel(xlab)
        self.chart_prob_hr_map.draw()

        # 2. O2Sat + Resp + Lactate
        axes2 = self.chart_o2_resp_lac.clear_and_get_axes(3, 1)
        for idx, (ax, var, unit) in enumerate((
            (axes2[0], "O2Sat", "O2Sat (%)"),
            (axes2[1], "Resp", "Resp (/min)"),
            (axes2[2], "Lactate", "Lactate (mmol/L)"),
        )):
            any_data = False
            for src_df, pid_lbl, col, mkr in ((a1, p1_id, THEME_COLORS["primary"], "o"), (a2, p2_id, THEME_COLORS["danger"], "s")):
                if var in src_df.columns:
                    sub = src_df[["AlignedHour", var]].dropna()
                    if not sub.empty:
                        ax.plot(sub["AlignedHour"], sub[var], marker=mkr, markersize=3.5, linewidth=1.7, color=col, label=f"{pid_lbl} {var}")
                        any_data = True
            if not any_data:
                ax.text(0.5, 0.5, f"{var} not measured in either patient during aligned window", transform=ax.transAxes, ha="center", va="center", color=THEME_COLORS["text_muted"])
            else:
                ChartWidget.style_legend(ax, loc="upper left", fontsize=8.0)
            ax.set_ylabel(unit)
        axes2[0].set_title(f"Aligned Respiratory (O2Sat, Resp) & Perfusion (Lactate) Comparison: {p1_id} vs {p2_id}")
        axes2[2].set_xlabel(xlab)
        self.chart_o2_resp_lac.draw()

        # 3. Top-10 SHAP & Organ System Intensity Comparison
        axes3 = self.chart_shap_org.clear_and_get_axes(1, 2)
        ax_sh, ax_or = axes3[0], axes3[1]

        s1_df = comp["patient1"]["shap"]["ranking_df"].set_index("feature")
        s2_df = comp["patient2"]["shap"]["ranking_df"].set_index("feature")
        top_feats = list(dict.fromkeys(list(s1_df.head(6).index) + list(s2_df.head(6).index)))[:10]
        y_pos = np.arange(len(top_feats))
        v1 = [float(s1_df.loc[f, "mean_abs_shap"]) if f in s1_df.index else 0.0 for f in top_feats]
        v2 = [float(s2_df.loc[f, "mean_abs_shap"]) if f in s2_df.index else 0.0 for f in top_feats]
        ax_sh.barh(y_pos + 0.18, v1[::-1], height=0.34, color=THEME_COLORS["primary"], label=p1_id)
        ax_sh.barh(y_pos - 0.18, v2[::-1], height=0.34, color=THEME_COLORS["danger"], label=p2_id)
        ax_sh.set_yticks(y_pos)
        ax_sh.set_yticklabels(top_feats[::-1], fontsize=8.0)
        ax_sh.set_xlabel("Mean |SHAP| Attribution")
        ax_sh.set_title("Top SHAP Features Comparison")
        ChartWidget.style_legend(ax_sh, loc="lower right", fontsize=8.0)

        sys_names = list(comp["patient1"]["organs"]["systems"].keys())
        o1_vals = [float(comp["patient1"]["organs"]["systems"][s]["signal_intensity_z"]) for s in sys_names]
        o2_vals = [float(comp["patient2"]["organs"]["systems"][s]["signal_intensity_z"]) for s in sys_names]
        yp2 = np.arange(len(sys_names))
        ax_or.barh(yp2 + 0.18, o1_vals[::-1], height=0.34, color=THEME_COLORS["primary"], label=p1_id)
        ax_or.barh(yp2 - 0.18, o2_vals[::-1], height=0.34, color=THEME_COLORS["danger"], label=p2_id)
        ax_or.set_yticks(yp2)
        ax_or.set_yticklabels(sys_names[::-1], fontsize=8.0)
        ax_or.set_xlabel("Cohort Deviation Signal Intensity (|z|)")
        ax_or.set_title("Physiological System Signal Comparison")
        ChartWidget.style_legend(ax_or, loc="lower right", fontsize=8.0)
        self.chart_shap_org.draw()
