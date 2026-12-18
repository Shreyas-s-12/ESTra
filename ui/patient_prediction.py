"""PATIENT INTELLIGENCE VIEW — Explainable sepsis prediction, patient comparison & 12-hour trend platform."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from backend.clinical_trends import explain_probability_curve
from backend.data_loader import load_patient_df
from backend.dataset_manager import filter_patient_index, get_patient_inspection_summary
from backend.export_manager import export_dataframe_csv
from backend.hourly_explainability import build_hourly_explainability_bundle, explain_hour_detail
from backend.plain_language_explainer import (
    CORE_13_VARIABLES,
    VARIABLE_PLAIN_SPECS,
    explain_all_core_variables,
    explain_probability_graph,
)
from backend.prediction import predict_for_patient
from backend.utils import WorkerThread
from backend.xgboost_model import get_centralized_model_status
from config import PREDICTIONS_DIR, RESEARCH_DISCLAIMER, THEME_COLORS
from ui.clinical_summary_view import ClinicalSummaryViewWidget
from ui.clinical_timeline import ClinicalTrendsWidget, TwelveHourTimelineWidget
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.explanation_panel import PlainExplanationPanel
from ui.components.metric_card import MetricCard
from ui.explainability_view import ExplainabilityViewWidget, OrganSystemWidget
from ui.hourly_explainability_view import HourlyExplainabilityWidget
from ui.patient_comparison import PatientComparisonWidget
from ui.theme.components import SectionHeader, StatusPill, TelemetryBanner
from ui.theme.light_theme import apply_panel_shadow


class PatientPredictionPage(QWidget):
    """Explainable clinical intelligence workstation with 7 analytical modules."""

    status_message = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._last_result: Optional[Dict[str, Any]] = None
        self._loaded_patient_df: Optional[pd.DataFrame] = None
        self._last_var_trends: Dict[str, Any] = {}
        self._last_curve_info: Optional[Dict[str, Any]] = None
        self._last_12h: Optional[Dict[str, Any]] = None
        self._last_patient_shap: Optional[Dict[str, Any]] = None
        self._last_population_shap: Optional[Dict[str, Any]] = None
        self._last_organ: Optional[Dict[str, Any]] = None
        self._last_comparison: Optional[Dict[str, Any]] = None
        self._last_hourly_bundle: Optional[Dict[str, Any]] = None
        self._selected_hour: Optional[int] = None
        self._prob_ax: Optional[Any] = None
        self._prob_points: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], float]] = None
        self._prob_hover_annot: Optional[Any] = None
        self._core_13_explanations: Dict[str, Dict[str, Any]] = {}
        self._worker: Optional[WorkerThread] = None
        self._bundle_worker: Optional[WorkerThread] = None
        self._build_ui()
        self.refresh_readiness()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        root = QVBoxLayout(content)
        root.setContentsMargins(20, 16, 20, 20)
        root.setSpacing(12)

        hdr = SectionHeader(
            title="EXPLAINABLE PATIENT INTELLIGENCE CENTER",
            subtitle="Individual prediction trajectories, patient-to-patient comparison, 12-hour clinical trends, SHAP & organ analysis.",
            uppercase_kicker="PATIENT-LEVEL INTELLIGENCE WORKSTATION",
        )
        self.ready_pill = StatusPill("Checking Model...", "neutral")
        hdr.actions_layout.addWidget(self.ready_pill)
        root.addWidget(hdr)

        # Mandatory Academic Research Disclaimer
        self.disclaimer_banner = TelemetryBanner(RESEARCH_DISCLAIMER, kind="warning")
        root.addWidget(self.disclaimer_banner)

        # Patient Search & Prediction Controls
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_panel_shadow(ctrl)
        ctrl_outer = QVBoxLayout(ctrl)
        ctrl_outer.setContentsMargins(14, 10, 14, 10)
        ctrl_outer.setSpacing(8)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel("Dataset:"))
        self.ds_combo = QComboBox()
        self.ds_combo.addItems(["Training Set A", "Training Set B"])
        row1.addWidget(self.ds_combo)

        row1.addWidget(QLabel("Patient ID:"))
        self.pid_edit = QLineEdit("p000009")
        self.pid_edit.setPlaceholderText("e.g. p000009 or p100013")
        self.pid_edit.setFixedWidth(135)
        row1.addWidget(self.pid_edit)

        self.load_only_btn = QPushButton("Load Patient")
        self.load_only_btn.clicked.connect(self._on_load_patient_only)
        row1.addWidget(self.load_only_btn)

        self.pick_sep_btn = QPushButton("Sample Sepsis Patient")
        self.pick_sep_btn.clicked.connect(lambda: self._pick_sample(True))
        row1.addWidget(self.pick_sep_btn)

        self.pick_non_btn = QPushButton("Sample Non-Sepsis Patient")
        self.pick_non_btn.clicked.connect(lambda: self._pick_sample(False))
        row1.addWidget(self.pick_non_btn)
        row1.addStretch()

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(QLabel("Classification Threshold:"))
        self.thresh_spin = QDoubleSpinBox()
        self.thresh_spin.setRange(0.05, 0.95)
        self.thresh_spin.setSingleStep(0.05)
        self.thresh_spin.setValue(0.50)
        row2.addWidget(self.thresh_spin)

        self.run_btn = QPushButton("Run Prediction & Full Intelligence")
        self.run_btn.setObjectName("PrimaryBtn")
        self.run_btn.clicked.connect(self._on_run_prediction)
        row2.addWidget(self.run_btn)

        self.export_btn = QPushButton("Export Predictions CSV")
        self.export_btn.setObjectName("SecondaryBtn")
        self.export_btn.clicked.connect(self._on_export_csv)
        row2.addWidget(self.export_btn)

        self.export_pdf_btn = QPushButton("Export Patient Analysis PDF")
        self.export_pdf_btn.setObjectName("SecondaryBtn")
        self.export_pdf_btn.clicked.connect(lambda: self.summary_view.export_pdf())
        row2.addWidget(self.export_pdf_btn)
        row2.addStretch()

        ctrl_outer.addLayout(row1)
        ctrl_outer.addLayout(row2)
        root.addWidget(ctrl)

        # Patient Overview KPI Panels
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.c_pid = MetricCard("Patient & ICU Span", "--", "Dataset & hours", THEME_COLORS["primary"], "prediction", THEME_COLORS["light_blue"])
        self.c_avail = MetricCard("Clinical Coverage", "--", "Available variables", THEME_COLORS["cyan"], "pulse", THEME_COLORS["light_cyan"])
        self.c_max_p = MetricCard("Predicted Risk (Max / Latest)", "--", "Mean & crossing", THEME_COLORS["warning"], "alert", "#FFFBEB")
        self.c_actual = MetricCard("Actual SepsisLabel", "--", "Pos / Neg hours", THEME_COLORS["danger"], "check", "#FEF2F2")
        for c in (self.c_pid, self.c_avail, self.c_max_p, self.c_actual):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Main 7-Tab Explainable Intelligence Workspace
        self.tabs = QTabWidget()

        # TAB 1: Individual Patient Analysis
        tab_ind = QWidget()
        ind_layout = QVBoxLayout(tab_ind)
        ind_layout.setContentsMargins(10, 10, 10, 10)
        ind_layout.setSpacing(10)

        chart_card = QFrame()
        chart_card.setObjectName("Card")
        apply_panel_shadow(chart_card)
        ccl = QVBoxLayout(chart_card)
        ccl.setContentsMargins(12, 10, 12, 10)
        ccl.setSpacing(6)
        self.prob_chart = ChartWidget((8.5, 3.4))
        self.prob_chart.setMinimumHeight(280)
        self.prob_chart.canvas.mpl_connect("button_press_event", self._on_prob_chart_clicked)
        self.prob_chart.canvas.mpl_connect("motion_notify_event", self._on_prob_chart_hover)
        ccl.addWidget(self.prob_chart)

        self.hour_quick_lbl = QLabel(
            "Interactive Graph: Click any hour on the probability curve above (or select a row in Tables A/B below) to inspect raw clinical changes & SHAP at that hour."
        )
        self.hour_quick_lbl.setWordWrap(True)
        self.hour_quick_lbl.setStyleSheet(
            "background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 6px; padding: 7px 10px; color: #1E3A8A; font-size: 11.5px; font-weight: 600;"
        )
        ccl.addWidget(self.hour_quick_lbl)

        self.prob_expl_panel = PlainExplanationPanel(why_title="Why does it matter?")
        ccl.addWidget(self.prob_expl_panel)
        ind_layout.addWidget(chart_card)

        ind_sub_tabs = QTabWidget()

        # Sub-tab 1 (default): Synchronized Hourly Explainability & Linked Tables A/B
        self.hourly_explain_widget = HourlyExplainabilityWidget()
        self.hourly_explain_widget.hour_selected.connect(self._on_hour_selected_everywhere)
        self.hourly_explain_widget.status_message.connect(self.status_message.emit)
        ind_sub_tabs.addTab(self.hourly_explain_widget, "Hourly Explainability && Linked Tables A/B")

        # Sub-tab 2: Plain-Language 13 Core Clinical Variable Explanations
        v13_wrap = QWidget()
        v13_lay = QVBoxLayout(v13_wrap)
        v13_lay.setContentsMargins(6, 8, 6, 6)
        v13_lay.setSpacing(8)

        v13_bar = QHBoxLayout()
        v13_bar.addWidget(QLabel("Inspect Measurement in Plain English:"))
        self.core_var_combo = QComboBox()
        for v_code in CORE_13_VARIABLES:
            pname = VARIABLE_PLAIN_SPECS.get(v_code, {}).get("plain_name", v_code)
            self.core_var_combo.addItem(f"{pname} ({v_code})", userData=v_code)
        self.core_var_combo.currentIndexChanged.connect(self._render_selected_core_var)
        v13_bar.addWidget(self.core_var_combo)
        v13_bar.addStretch()
        v13_lay.addLayout(v13_bar)

        self.core_var_panel = PlainExplanationPanel(why_title="Why should I care?")
        v13_lay.addWidget(self.core_var_panel)

        self.core_all_box = QTextEdit()
        self.core_all_box.setReadOnly(True)
        self.core_all_box.setMinimumHeight(220)
        self.core_all_box.setStyleSheet(
            "QTextEdit { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 10px; font-size: 12px; color: #0F172A; }"
        )
        v13_lay.addWidget(self.core_all_box)
        ind_sub_tabs.addTab(v13_wrap, "Plain-Language Readings (13 Measurements)")

        p_tbl_wrap = QWidget()
        ptw = QVBoxLayout(p_tbl_wrap)
        ptw.setContentsMargins(4, 6, 4, 4)
        self.pred_model = PandasTableModel(highlight_missing=False, highlight_sepsis=True)
        self.pred_table = DataTableView()
        self.pred_table.setModel(self.pred_model)
        self.pred_table.setMinimumHeight(230)
        ptw.addWidget(self.pred_table)
        ind_sub_tabs.addTab(p_tbl_wrap, "Hourly Predictions Table")

        c_tbl_wrap = QWidget()
        ctw = QVBoxLayout(c_tbl_wrap)
        ctw.setContentsMargins(4, 6, 4, 4)
        self.clin_model = PandasTableModel(highlight_missing=True, highlight_sepsis=True)
        self.clin_table = DataTableView()
        self.clin_table.setModel(self.clin_model)
        self.clin_table.setMinimumHeight(230)
        ctw.addWidget(self.clin_table)
        ind_sub_tabs.addTab(c_tbl_wrap, "Raw Clinical Observations Table")
        ind_layout.addWidget(ind_sub_tabs)

        self.tabs.addTab(tab_ind, "1. Individual Patient Analysis")

        # TAB 2: Patient Comparison
        self.comparison_widget = PatientComparisonWidget()
        self.comparison_widget.comparison_completed.connect(self._on_comparison_completed)
        self.comparison_widget.status_message.connect(self.status_message.emit)
        self.tabs.addTab(self.comparison_widget, "2. Patient Comparison")

        # TAB 3: Clinical Variable Trends
        self.trends_widget = ClinicalTrendsWidget()
        self.tabs.addTab(self.trends_widget, "3. Clinical Variable Trends")

        # TAB 4: 12-Hour Clinical Timeline
        self.timeline_12h_widget = TwelveHourTimelineWidget()
        self.timeline_12h_widget.window_updated.connect(self._on_12h_window_updated)
        self.tabs.addTab(self.timeline_12h_widget, "4. 12-Hour Clinical Timeline")

        # TAB 5: Model Explainability (SHAP)
        self.explainability_widget = ExplainabilityViewWidget()
        self.explainability_widget.shap_computed.connect(self._on_shap_computed)
        self.explainability_widget.status_message.connect(self.status_message.emit)
        self.tabs.addTab(self.explainability_widget, "5. Model Explainability")

        # TAB 6: Organ System Analysis
        self.organ_widget = OrganSystemWidget()
        self.tabs.addTab(self.organ_widget, "6. Organ System Analysis")

        # TAB 7: Clinical Summary Report & PDF Export
        self.summary_view = ClinicalSummaryViewWidget()
        self.summary_view.status_message.connect(self.status_message.emit)
        self.tabs.addTab(self.summary_view, "7. Clinical Summary Report")

        root.addWidget(self.tabs, 1)

    def _pick_sample(self, sepsis: bool) -> None:
        ds = self.ds_combo.currentText()
        flt = "Sepsis-Positive" if sepsis else "Non-Sepsis"
        df = filter_patient_index(ds, sepsis_filter=flt)
        if not df.empty:
            sample_row = df.sample(n=1).iloc[0]
            self.pid_edit.setText(str(sample_row["patient_id"]))
            self._on_run_prediction()

    def _on_load_patient_only(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        ds = self.ds_combo.currentText()
        pid = self.pid_edit.text().strip()
        if not pid:
            QMessageBox.information(self, "Patient ID Required", "Please enter a valid Patient ID.")
            return
        self.load_only_btn.setEnabled(False)
        self.status_message.emit(f"Loading patient {pid} ({ds})...")
        self._worker = WorkerThread(load_patient_df, ds, pid, include_metadata=True)
        self._worker.finished_result.connect(self._on_patient_only_loaded)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _update_patient_overview_cards(self, pat_df: pd.DataFrame) -> None:
        self._loaded_patient_df = pat_df
        summ = get_patient_inspection_summary(pat_df)
        h_min = float(pat_df["Hour"].min()) if "Hour" in pat_df.columns and not pat_df.empty else 0.0
        h_max = float(pat_df["Hour"].max()) if "Hour" in pat_df.columns and not pat_df.empty else 0.0
        self.c_pid.set_value(
            summ["patient_id"],
            f"{summ['dataset']} • {summ['total_observations']} hrs ({h_min:g}–{h_max:g})",
        )
        self.c_avail.set_value(
            f"{summ['available_clinical_variables']} / {summ['total_clinical_variables']}",
            f"Missing cells: {summ['missing_pct']}%",
        )
        sep_status = (
            f"Positive ({summ['sepsis_pos_obs']} pos)"
            if summ["sepsis_positive_patient"]
            else f"Negative (0 pos)"
        )
        self.c_actual.set_value(
            sep_status,
            f"Pos: {summ['sepsis_pos_obs']} hrs | Neg: {summ['sepsis_neg_obs']} hrs",
        )
        self.clin_model.set_dataframe(pat_df)
        self._core_13_explanations = explain_all_core_variables(pat_df)
        self._render_selected_core_var()
        self._render_all_core_vars_list()

    def _render_selected_core_var(self) -> None:
        v_code = self.core_var_combo.currentData()
        ex = self._core_13_explanations.get(str(v_code)) if v_code else None
        if not ex:
            return
        self.core_var_panel.set_explanation(
            ex["what_am_i_looking_at"],
            ex["what_happened"],
            ex["why_should_i_care"],
            ex["advanced_details"],
        )

    def _render_all_core_vars_list(self) -> None:
        if not self._core_13_explanations:
            return
        blocks = []
        for idx, v_code in enumerate(CORE_13_VARIABLES, start=1):
            ex = self._core_13_explanations.get(v_code)
            if not ex:
                continue
            blocks.append(
                f"{idx}. {ex['plain_name']}\n"
                f"   • What am I looking at? {ex['what_am_i_looking_at']}\n"
                f"   • What happened? {ex['what_happened']}\n"
                f"   • Why should I care? {ex['why_should_i_care']}"
            )
        self.core_all_box.setPlainText("\n\n".join(blocks))

    def _on_patient_only_loaded(self, pat_df: pd.DataFrame) -> None:
        self.load_only_btn.setEnabled(True)
        self._update_patient_overview_cards(pat_df)
        self.c_max_p.set_value("--", "Click 'Run Prediction & Full Intelligence' to score")
        self.comparison_widget.sync_patient1(
            self.ds_combo.currentText(), str(pat_df["PatientID"].iloc[0]), self.thresh_spin.value()
        )
        self.status_message.emit(f"Loaded {pat_df['PatientID'].iloc[0]} ({len(pat_df)} hrs).")

    def refresh_readiness(self) -> bool:
        """Check centralized model + preprocessing artifact verification cleanly."""
        ms = get_centralized_model_status()
        self.ready_pill.set_state(ms["status"], ms["badge_kind"])
        self.ready_pill.setToolTip(ms["detail"])
        self.run_btn.setEnabled(ms["verified"])
        return bool(ms["verified"])

    def _on_run_prediction(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        ms = get_centralized_model_status()
        self.ready_pill.set_state(ms["status"], ms["badge_kind"])
        self.ready_pill.setToolTip(ms["detail"])
        if not ms["verified"]:
            QMessageBox.warning(
                self,
                ms["status"],
                f"Prediction cannot proceed ({ms['status']}):\n\n{ms['detail']}\n\nSee logs/estra_errors.log for details.",
            )
            return
        ds = self.ds_combo.currentText()
        pid = self.pid_edit.text().strip()
        if not pid:
            QMessageBox.information(self, "Patient ID Required", "Please enter a valid Patient ID.")
            return
        thresh = self.thresh_spin.value()

        self.run_btn.setEnabled(False)
        self.load_only_btn.setEnabled(False)
        self.status_message.emit(f"Running XGBoost intelligence pipeline for {pid} ({ds})...")

        self._worker = WorkerThread(predict_for_patient, ds, pid, threshold=thresh, save_csv=False)
        self._worker.finished_result.connect(self._on_prediction_ready)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_prediction_ready(self, res: Dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.load_only_btn.setEnabled(True)
        self._last_result = res
        self._last_patient_shap = None
        self._last_comparison = None
        self._last_hourly_bundle = None
        self._selected_hour = None
        pred_df: pd.DataFrame = res["predictions_df"]
        pat_df: pd.DataFrame = res["patient_df"]

        # Tab 1: Overview cards, annotated curve, narrative & tables
        self._update_patient_overview_cards(pat_df)
        curve = explain_probability_curve(res)
        self._last_curve_info = curve

        latest_p = curve.get("latest_probability", res.get("mean_probability", 0.0))
        crossing = curve.get("first_threshold_crossing")
        thresh_pct = int(round(float(res["threshold"]) * 100))
        cross_txt = f"Crossed {thresh_pct}% @ Hr {crossing:g}" if crossing is not None else f"Never crossed {thresh_pct}%"
        self.c_max_p.set_value(
            f"{res['max_probability'] * 100:.1f}% / {latest_p * 100:.1f}%",
            f"Mean {res['mean_probability'] * 100:.1f}% • {cross_txt}",
        )

        self.pred_model.set_dataframe(pred_df)
        self._render_prob_chart(res)
        graph_plain = explain_probability_graph(res, curve)
        self.prob_expl_panel.set_explanation(
            graph_plain["what_am_i_looking_at"],
            graph_plain["what_happened"],
            graph_plain["why_does_it_matter"],
            graph_plain["advanced_details"],
            happened_metrics=graph_plain.get("what_happened_metrics"),
        )

        # Tab 2: Sync Patient 1 into Comparison workspace
        self.comparison_widget.sync_patient1(res["dataset"], res["patient_id"], res["threshold"])

        # Tab 3: Clinical Variable Trends
        self._last_var_trends = self.trends_widget.update_patient(res)

        # Tab 4: 12-Hour Clinical Timeline
        self._last_12h = self.timeline_12h_widget.update_patient(res, self._last_var_trends)

        # Tab 6 (initial non-SHAP pass before SHAP worker returns)
        self._last_organ = self.organ_widget.update_patient(res, patient_shap=None)

        # Tab 7 (initial summary pass, updated again once SHAP finishes)
        self.summary_view.update_state(
            pred_res=res,
            var_trends=self._last_var_trends,
            curve_info=self._last_curve_info,
            window_12h=self._last_12h,
            patient_shap=None,
            population_shap=self._last_population_shap,
            organ_summary=self._last_organ,
            comparison=None,
        )

        # Tab 5: Launch asynchronous Patient + Population SHAP computation
        self.explainability_widget.set_patient_prediction(res, auto_compute=True)
        self.status_message.emit(f"Patient analysis ready for {res['patient_id']} (computing SHAP in background...).")

    def _on_shap_computed(self, patient_shap: Dict[str, Any], population_shap: Dict[str, Any]) -> None:
        self._last_patient_shap = patient_shap
        self._last_population_shap = population_shap
        if self._last_result is not None:
            self._last_organ = self.organ_widget.update_patient(self._last_result, patient_shap=patient_shap)
            if self._last_comparison is not None:
                self.organ_widget.set_comparison_result(self._last_comparison)
            self.summary_view.update_state(
                patient_shap=patient_shap,
                population_shap=population_shap,
                organ_summary=self._last_organ,
            )
            # Compute hourly change + SHAP delta bundle cleanly on background worker
            if self._bundle_worker is None or not self._bundle_worker.isRunning():
                res_snap = self._last_result
                self._bundle_worker = WorkerThread(build_hourly_explainability_bundle, res_snap, patient_shap)
                self._bundle_worker.finished_result.connect(self._on_hourly_bundle_ready)
                self._bundle_worker.failed.connect(self._on_failed)
                self._bundle_worker.start()

    def _on_hourly_bundle_ready(self, bundle: Dict[str, Any]) -> None:
        self._last_hourly_bundle = bundle
        peak_hr = int(bundle["hours"][np.argmax(bundle["probs"])]) if len(bundle["hours"]) else None
        init_hr = self._selected_hour if self._selected_hour is not None else peak_hr
        detail = self.hourly_explain_widget.set_bundle(bundle, initial_hour=init_hr)
        self.timeline_12h_widget.set_explainability_bundle(bundle)
        if detail is not None:
            self._apply_hour_sync_visuals(detail)
        self.status_message.emit(
            f"Full hourly explainability, SHAP deltas & 12h trajectories ready for {bundle['patient_id']}."
        )

    def _on_prob_chart_clicked(self, event) -> None:
        if event is None or event.xdata is None or self._last_hourly_bundle is None:
            return
        hrs = self._last_hourly_bundle["hours"]
        if len(hrs) == 0:
            return
        nearest_hr = int(hrs[int(np.argmin(np.abs(hrs.astype(float) - float(event.xdata))))])
        detail = self.hourly_explain_widget.select_hour(nearest_hr, emit_signal=False)
        if detail is not None:
            self._apply_hour_sync_visuals(detail)

    def _on_hour_selected_everywhere(self, hour: int) -> None:
        if self._last_hourly_bundle is None:
            return
        detail = explain_hour_detail(self._last_hourly_bundle, target_hour=hour)
        self._apply_hour_sync_visuals(detail)

    def _apply_hour_sync_visuals(self, detail: Dict[str, Any]) -> None:
        hr = int(detail["hour"])
        self._selected_hour = hr
        if self._last_result is not None:
            self._render_prob_chart(self._last_result)
        pinfo = detail["prob_change_info"]
        prev_s = f"{pinfo['prev_prob'] * 100:.1f}% ({pinfo['pct_point_change']:+.1f} pp)" if pinfo["prev_prob"] is not None else "N/A (first hour)"
        pred_cls_txt = "Predicted Positive" if pinfo["predicted_class"] == 1 else "Predicted Negative"
        top_sh = ", ".join(
            f"{r['Feature']} ({r['SHAP Contribution (Log-Odds)']:+.3f})"
            for _, r in detail["shap_topn_df"].head(3).iterrows()
        )
        chg_obs = ", ".join((detail["increased_vars"] + detail["decreased_vars"])[:3]) or "no notable raw vital shift"
        self.hour_quick_lbl.setText(
            f"Selected Hour {hr}  |  Predicted Risk: {pinfo['current_prob'] * 100:.1f}% (Prev: {prev_s})  |  "
            f"Threshold: {int(round(pinfo['threshold'] * 100))}% ({pred_cls_txt})  |  "
            f"Actual SepsisLabel: {pinfo['actual_label']}  |  Top SHAP: {top_sh}  |  Changed Obs: {chg_obs}"
        )
        self.trends_widget.set_selected_hour(hr)
        self.explainability_widget.select_hour(hr)
        self.organ_widget.set_organ_hour_comparison(detail.get("organ_hour_comparison", {}))

    def _on_comparison_completed(self, cmp_res: Dict[str, Any]) -> None:
        self._last_comparison = cmp_res
        self.explainability_widget.set_comparison_result(cmp_res)
        self.organ_widget.set_comparison_result(cmp_res)
        self.summary_view.update_state(comparison=cmp_res)

    def _on_12h_window_updated(self, win_res: Dict[str, Any]) -> None:
        self._last_12h = win_res
        if self._last_result is not None:
            self.summary_view.update_state(window_12h=win_res)

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.load_only_btn.setEnabled(True)
        first = err.strip().splitlines()[0] if err else "Unknown error"
        QMessageBox.warning(self, "Prediction Error", f"{first}\n\nDetails written to logs/estra_errors.log.")

    def _render_prob_chart(self, res: Dict[str, Any]) -> None:
        df = res["predictions_df"].sort_values("Hour").reset_index(drop=True)
        ax = self.prob_chart.clear_and_get_axes()

        hours = df["Hour"].to_numpy(dtype=int)
        probs = df["PredictedProbability"].to_numpy(dtype=float)
        probs_pct = probs * 100.0
        preds = df["PredictedClass"].to_numpy(dtype=int)
        act_lbls = df["ActualSepsisLabel"].to_numpy(dtype=int) if "ActualSepsisLabel" in df.columns else None
        thresh = float(res["threshold"])
        thresh_pct = thresh * 100.0

        ax.plot(hours, probs_pct, linewidth=2.1, color=THEME_COLORS["primary"], label="Predicted Probability (%)", zorder=2)
        ax.axhline(
            thresh_pct,
            linestyle="--",
            color=THEME_COLORS["warning"],
            linewidth=1.5,
            label=f"Prediction Threshold ({thresh_pct:.0f}%)",
            zorder=2,
        )

        high_mask = probs >= thresh
        low_mask = ~high_mask
        if low_mask.any():
            ax.scatter(
                hours[low_mask],
                probs_pct[low_mask],
                color=THEME_COLORS["primary"],
                s=20,
                zorder=3,
                label=f"Predicted Negative (< {thresh_pct:.0f}%)",
            )
        if high_mask.any():
            ax.scatter(
                hours[high_mask],
                probs_pct[high_mask],
                color=THEME_COLORS["danger"],
                s=30,
                zorder=4,
                label=f"Predicted Positive (>= {thresh_pct:.0f}%)",
            )

        if act_lbls is not None:
            sep_mask = act_lbls == 1
            if sep_mask.any():
                ax.fill_between(
                    hours,
                    0,
                    100,
                    where=sep_mask,
                    color=THEME_COLORS["danger"],
                    alpha=0.14,
                    label="Actual SepsisLabel=1 (Retrospective)",
                )

        # Annotate the exact first observation (Hour 1) clearly without overlapping the curve
        if len(hours) > 0:
            h0, p0 = int(hours[0]), float(probs_pct[0])
            y_off = -26 if p0 >= 70.0 else 18
            ax.annotate(
                f"Hour {h0}: {p0:.1f}%",
                xy=(h0, p0),
                xytext=(14, y_off),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#2563EB", lw=1.1, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.1),
                zorder=7,
            )

        if self._selected_hour is not None and int(self._selected_hour) in set(hours.tolist()):
            pos_i = int(np.where(hours == int(self._selected_hour))[0][0])
            ax.axvline(
                self._selected_hour,
                color="#0891B2",
                linestyle=":",
                linewidth=1.8,
                zorder=4,
                label=f"Selected Hour {self._selected_hour}",
            )
            ax.scatter(
                [hours[pos_i]],
                [probs_pct[pos_i]],
                s=125,
                facecolors="none",
                edgecolors="#0F172A",
                linewidths=2.1,
                zorder=6,
            )

        # Y-axis strictly 0% to 100% with ticks at 0%, 20%, 40%, 60%, 80%, 100%
        ax.set_ylim(-4, 106)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])

        # X-axis starts cleanly from Hour 1 (first observation hour) without showing Hour 0 tick
        first_hr = int(hours[0]) if len(hours) else 1
        last_hr = int(hours[-1]) if len(hours) else 1
        pad_r = max(0.8, 0.03 * max(1, last_hr - first_hr))
        ax.set_xlim(first_hr - 0.5, last_hr + pad_r)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _pos: f"{int(round(x))}" if x >= first_hr - 1e-6 else "")
        )

        ax.set_title(f"Patient {res['patient_id']} ({res['dataset']}) — Hourly Predicted Sepsis Risk (%)")
        ax.set_xlabel("ICU Hour")
        ax.set_ylabel("Predicted Probability (%)")

        # Keep legend away from top-left Hour 1 annotation
        leg_loc = "lower right" if (len(probs_pct) > 0 and probs_pct[0] >= 55.0) else "upper right"
        ChartWidget.style_legend(ax, loc=leg_loc, fontsize=8.0)

        # Hover annotation handle (shown interactively on mouse move over canvas)
        self._prob_ax = ax
        self._prob_points = (hours, probs_pct, preds, act_lbls, thresh_pct)
        self._prob_hover_annot = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=8.0,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec="#0891B2", lw=1.1, alpha=0.97),
            arrowprops=dict(arrowstyle="->", color="#0891B2", lw=0.9),
            zorder=9,
        )
        self._prob_hover_annot.set_visible(False)
        self.prob_chart.draw()

    def _on_prob_chart_hover(self, event) -> None:
        if (
            event is None
            or self._prob_ax is None
            or self._prob_points is None
            or self._prob_hover_annot is None
        ):
            return
        if event.inaxes != self._prob_ax or event.x is None or event.y is None:
            if self._prob_hover_annot.get_visible():
                self._prob_hover_annot.set_visible(False)
                self.prob_chart.canvas.draw_idle()
            return

        hours, probs_pct, preds, act_lbls, thresh_pct = self._prob_points
        if len(hours) == 0:
            return
        pts_disp = self._prob_ax.transData.transform(np.column_stack([hours.astype(float), probs_pct]))
        dists = np.hypot(pts_disp[:, 0] - float(event.x), pts_disp[:, 1] - float(event.y))
        best_i = int(np.argmin(dists))
        if dists[best_i] > 22.0:
            if self._prob_hover_annot.get_visible():
                self._prob_hover_annot.set_visible(False)
                self.prob_chart.canvas.draw_idle()
            return

        hr_v = int(hours[best_i])
        pr_v = float(probs_pct[best_i])
        cls_txt = f"Positive (>= {thresh_pct:.0f}%)" if int(preds[best_i]) == 1 else f"Negative (< {thresh_pct:.0f}%)"
        act_txt = (
            ("Positive (1)" if int(act_lbls[best_i]) == 1 else "Negative (0)")
            if act_lbls is not None
            else "Unavailable"
        )
        # Flip tooltip left/down near top or right edge so it stays inside canvas
        x_mid = 0.5 * (self._prob_ax.get_xlim()[0] + self._prob_ax.get_xlim()[1])
        x_off = -145 if hr_v > x_mid else 12
        y_off = -58 if pr_v > 72.0 else 12
        self._prob_hover_annot.xy = (hr_v, pr_v)
        self._prob_hover_annot.set_position((x_off, y_off))
        self._prob_hover_annot.set_text(
            f"ICU Hour: {hr_v}\n"
            f"Predicted Probability: {pr_v:.1f}%\n"
            f"Classification: {cls_txt}\n"
            f"Actual SepsisLabel: {act_txt}"
        )
        self._prob_hover_annot.set_visible(True)
        self.prob_chart.canvas.draw_idle()

    def _on_export_csv(self) -> None:
        if self._last_result is None:
            QMessageBox.information(self, "No Predictions", "Run prediction for a patient first.")
            return
        pid = self._last_result["patient_id"]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Patient Predictions CSV", str(PREDICTIONS_DIR / f"{pid}_predictions.csv"), "CSV Files (*.csv)"
        )
        if path:
            export_dataframe_csv(self._last_result["predictions_df"], Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved predictions CSV to:\n{path}")
