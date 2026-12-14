"""PATIENT INTELLIGENCE VIEW — Patient-level clinical timeline & sepsis probability scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from PyQt6.QtCore import pyqtSignal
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
    QVBoxLayout,
    QWidget,
)

from backend.data_loader import load_patient_df
from backend.dataset_manager import filter_patient_index, get_patient_inspection_summary
from backend.export_manager import export_dataframe_csv
from backend.prediction import predict_for_patient
from backend.utils import WorkerThread
from backend.xgboost_model import get_centralized_model_status
from config import (
    CLINICAL_COLUMNS,
    PREDICTIONS_DIR,
    RESEARCH_DISCLAIMER,
    TARGET_COLUMN,
    THEME_COLORS,
)
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.metric_card import MetricCard
from ui.theme.components import SectionHeader, StatusPill, TelemetryBanner
from ui.theme.light_theme import apply_panel_shadow


class PatientPredictionPage(QWidget):
    """Clinical research workstation for inspecting patient timelines and running XGBoost scoring."""

    status_message = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._last_result: Optional[Dict[str, Any]] = None
        self._loaded_patient_df: Optional[pd.DataFrame] = None
        self._worker: Optional[WorkerThread] = None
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
            title="PATIENT INTELLIGENCE VIEW",
            subtitle="Inspect individual ICU clinical timelines and run hourly XGBoost sepsis probability estimation.",
            uppercase_kicker="PATIENT-LEVEL PREDICTION WORKSTATION",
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

        self.run_btn = QPushButton("Run Prediction")
        self.run_btn.setObjectName("PrimaryBtn")
        self.run_btn.clicked.connect(self._on_run_prediction)
        row2.addWidget(self.run_btn)

        self.export_btn = QPushButton("Export Predictions CSV")
        self.export_btn.clicked.connect(self._on_export_csv)
        row2.addWidget(self.export_btn)
        row2.addStretch()

        ctrl_outer.addLayout(row1)
        ctrl_outer.addLayout(row2)
        root.addWidget(ctrl)

        # Patient Overview KPI Panels
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.c_pid = MetricCard("Patient ID", "--", "Dataset & observations", THEME_COLORS["primary"], "prediction", THEME_COLORS["light_blue"])
        self.c_avail = MetricCard("Clinical Measurements", "--", "Available variables", THEME_COLORS["cyan"], "pulse", THEME_COLORS["light_cyan"])
        self.c_max_p = MetricCard("Max Predicted Probability", "--", "Mean probability", THEME_COLORS["warning"], "alert", "#FFFBEB")
        self.c_actual = MetricCard("Actual SepsisLabel", "--", "Threshold exceedances", THEME_COLORS["danger"], "check", "#FEF2F2")
        for c in (self.c_pid, self.c_avail, self.c_max_p, self.c_actual):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Tabs: Prediction Panel | Clinical Timeline Workspace | Clinical Observations Table
        tabs = QTabWidget()

        # Tab 1: Prediction Panel (Probability Trend Chart + Hourly Prediction Table)
        tab_pred = QWidget()
        pred_layout = QVBoxLayout(tab_pred)
        pred_layout.setContentsMargins(10, 10, 10, 10)
        pred_layout.setSpacing(10)

        self.prob_chart = ChartWidget((10.5, 3.4))
        self.prob_chart.setMinimumHeight(280)
        pred_layout.addWidget(self.prob_chart)

        self.pred_model = PandasTableModel(highlight_missing=False, highlight_sepsis=True)
        self.pred_table = DataTableView()
        self.pred_table.setModel(self.pred_model)
        self.pred_table.setMinimumHeight(240)
        pred_layout.addWidget(self.pred_table)
        tabs.addTab(tab_pred, "Prediction Results && Probability Trend")

        # Tab 2: Clinical Timeline Workspace (User-Selectable Variables across Hours)
        tab_time = QWidget()
        time_layout = QVBoxLayout(tab_time)
        time_layout.setContentsMargins(10, 10, 10, 10)
        time_layout.setSpacing(10)

        t_bar = QHBoxLayout()
        t_bar.addWidget(QLabel("Primary Clinical Variable:"))
        self.tl_var1_combo = QComboBox()
        self.tl_var1_combo.addItems(CLINICAL_COLUMNS)
        self.tl_var1_combo.setCurrentText("HR")
        self.tl_var1_combo.currentTextChanged.connect(self._render_clinical_timeline)
        t_bar.addWidget(self.tl_var1_combo)

        t_bar.addWidget(QLabel("Secondary Variable:"))
        self.tl_var2_combo = QComboBox()
        self.tl_var2_combo.addItems(["None"] + CLINICAL_COLUMNS)
        self.tl_var2_combo.setCurrentText("MAP")
        self.tl_var2_combo.currentTextChanged.connect(self._render_clinical_timeline)
        t_bar.addWidget(self.tl_var2_combo)
        t_bar.addStretch()
        time_layout.addLayout(t_bar)

        self.timeline_chart = ChartWidget((10.5, 4.2))
        self.timeline_chart.setMinimumHeight(380)
        time_layout.addWidget(self.timeline_chart)
        tabs.addTab(tab_time, "Clinical Timeline Workspace")

        # Tab 3: Patient Clinical Observations Table
        tab_clin = QWidget()
        clin_layout = QVBoxLayout(tab_clin)
        clin_layout.setContentsMargins(10, 10, 10, 10)
        self.clin_model = PandasTableModel(highlight_missing=True, highlight_sepsis=True)
        self.clin_table = DataTableView()
        self.clin_table.setModel(self.clin_model)
        self.clin_table.setMinimumHeight(460)
        clin_layout.addWidget(self.clin_table)
        tabs.addTab(tab_clin, "Clinical Observations Table")

        root.addWidget(tabs, 1)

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
        self.c_pid.set_value(summ["patient_id"], f"{summ['dataset']} • {summ['total_observations']} hrs")
        self.c_avail.set_value(
            f"{summ['available_clinical_variables']} / {summ['total_clinical_variables']}",
            f"Missing cells: {summ['missing_pct']}%",
        )
        sep_status = (
            f"Positive ({summ['sepsis_pos_obs']} hrs)"
            if summ["sepsis_positive_patient"]
            else f"Negative ({summ['sepsis_neg_obs']} hrs)"
        )
        self.c_actual.set_value(sep_status, "Retrospective SepsisLabel")
        self.clin_model.set_dataframe(pat_df)
        self._render_clinical_timeline()

    def _on_patient_only_loaded(self, pat_df: pd.DataFrame) -> None:
        self.load_only_btn.setEnabled(True)
        self._update_patient_overview_cards(pat_df)
        self.c_max_p.set_value("--", "Click 'Run Prediction' to score")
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
        self.status_message.emit(f"Running XGBoost prediction for {pid} ({ds})...")

        self._worker = WorkerThread(predict_for_patient, ds, pid, threshold=thresh, save_csv=False)
        self._worker.finished_result.connect(self._on_prediction_ready)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_prediction_ready(self, res: Dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.load_only_btn.setEnabled(True)
        self._last_result = res
        pred_df: pd.DataFrame = res["predictions_df"]
        pat_df: pd.DataFrame = res["patient_df"]

        self._update_patient_overview_cards(pat_df)
        self.c_max_p.set_value(
            f"{res['max_probability']:.4f}",
            f"Mean: {res['mean_probability']:.4f} | >= {res['threshold']:.2f}: {res['positive_hours_predicted']} hrs",
        )

        self.pred_model.set_dataframe(pred_df)
        self._render_prob_chart(res)
        self.status_message.emit(f"Prediction complete for {res['patient_id']}.")

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.load_only_btn.setEnabled(True)
        first = err.strip().splitlines()[0]
        QMessageBox.warning(self, "Prediction Error", f"{first}\n\nDetails written to logs/estra_errors.log.")

    def _render_prob_chart(self, res: Dict[str, Any]) -> None:
        df = res["predictions_df"]
        ax = self.prob_chart.clear_and_get_axes()

        hours = df["Hour"].to_numpy()
        probs = df["PredictedProbability"].to_numpy()
        ax.plot(hours, probs, marker="o", markersize=3.5, linewidth=2.2, color=THEME_COLORS["primary"], label="Predicted Probability")
        ax.axhline(res["threshold"], linestyle="--", color=THEME_COLORS["warning"], linewidth=1.4, label=f"Threshold ({res['threshold']:.2f})")

        high_mask = probs >= res["threshold"]
        if high_mask.any():
            ax.scatter(hours[high_mask], probs[high_mask], color=THEME_COLORS["warning"], s=24, zorder=4)

        if "ActualSepsisLabel" in df.columns:
            sep_mask = df["ActualSepsisLabel"].to_numpy() == 1
            if sep_mask.any():
                ax.fill_between(
                    hours, 0, 1, where=sep_mask, color=THEME_COLORS["danger"], alpha=0.14,
                    label="Actual SepsisLabel=1 (Retrospective)",
                )

        ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"Patient {res['patient_id']} ({res['dataset']}) — Hourly Predicted Probability Trend")
        ax.set_xlabel("ICU Hour")
        ax.set_ylabel("Predicted Probability")
        ChartWidget.style_legend(ax, loc="upper left")
        self.prob_chart.draw()

    def _render_clinical_timeline(self) -> None:
        if self._loaded_patient_df is None or self._loaded_patient_df.empty:
            return
        df = self._loaded_patient_df
        v1 = self.tl_var1_combo.currentText()
        v2 = self.tl_var2_combo.currentText()

        ax = self.timeline_chart.clear_and_get_axes()
        valid1 = df.dropna(subset=[v1])
        if not valid1.empty:
            ax.plot(valid1["Hour"], valid1[v1], marker="o", markersize=4, linewidth=2.0, color=THEME_COLORS["primary"], label=v1)
        ax.set_xlabel("ICU Hour")
        ax.set_ylabel(v1, color=THEME_COLORS["primary"])

        if v2 and v2 != "None" and v2 != v1:
            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_color(THEME_COLORS["border"])
            ax2.tick_params(colors=THEME_COLORS["cyan"], labelsize=8.5)
            valid2 = df.dropna(subset=[v2])
            if not valid2.empty:
                ax2.plot(valid2["Hour"], valid2[v2], marker="s", markersize=3.5, linewidth=1.8, linestyle="--", color=THEME_COLORS["cyan"], label=v2)
            ax2.set_ylabel(v2, color="#0891B2")

        if TARGET_COLUMN in df.columns:
            sep_rows = df[df[TARGET_COLUMN] == 1]
            if not sep_rows.empty:
                ax.axvspan(sep_rows["Hour"].min(), sep_rows["Hour"].max(), color=THEME_COLORS["danger"], alpha=0.12, label="Actual SepsisLabel=1")

        pid = str(df["PatientID"].iloc[0])
        ax.set_title(f"Clinical Timeline — Patient {pid} ({v1}" + (f" & {v2}" if v2 not in ("None", v1) else "") + ")")
        ChartWidget.style_legend(ax, loc="upper left")
        self.timeline_chart.draw()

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
