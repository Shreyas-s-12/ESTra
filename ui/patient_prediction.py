"""Patient-Level Prediction page in Premium Light Theme."""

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
from backend.dataset_manager import filter_patient_index
from backend.export_manager import export_dataframe_csv
from backend.prediction import predict_for_patient
from backend.utils import WorkerThread
from config import PREDICTIONS_DIR, RESEARCH_DISCLAIMER, THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.metric_card import MetricCard
from ui.styles import apply_card_shadow


class PatientPredictionPage(QWidget):
    """Run hourly sepsis risk probability inference on individual patient CSV records."""

    status_message = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._last_result: Optional[Dict[str, Any]] = None
        self._worker: Optional[WorkerThread] = None
        self._build_ui()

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
        root.setContentsMargins(24, 18, 24, 24)
        root.setSpacing(12)

        title = QLabel("Patient-Level Prediction")
        title.setStyleSheet(f"font-size: 19pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        root.addWidget(title)

        # Light Amber Research Disclaimer Banner
        disc = QFrame()
        disc.setStyleSheet(
            f"background-color: #FFFBEB; border: 1px solid #FDE68A; "
            f"border-left: 4px solid {THEME_COLORS['warning']}; border-radius: 8px; padding: 8px;"
        )
        disc_layout = QHBoxLayout(disc)
        disc_layout.setContentsMargins(8, 2, 8, 2)
        disc_lbl = QLabel(RESEARCH_DISCLAIMER)
        disc_lbl.setWordWrap(True)
        disc_lbl.setStyleSheet("color: #92400E; font-size: 9pt; font-weight: 600; background: transparent;")
        disc_layout.addWidget(disc_lbl)
        root.addWidget(disc)

        # Controls Card (2 clean rows)
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_card_shadow(ctrl)
        ctrl_outer = QVBoxLayout(ctrl)
        ctrl_outer.setContentsMargins(14, 12, 14, 12)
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
        self.pid_edit.setMaximumWidth(150)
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
        row2.addWidget(QLabel("Probability Threshold:"))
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

        # KPI Cards
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.c_pid = MetricCard("Patient ID", "--", "Dataset", THEME_COLORS["primary"], "prediction", THEME_COLORS["light_blue"])
        self.c_max_p = MetricCard("Max Predicted Probability", "--", "Mean probability", THEME_COLORS["warning"], "pulse", "#FFFBEB")
        self.c_pos_h = MetricCard("Hours >= Threshold", "--", "Configured threshold", THEME_COLORS["danger"], "alert", "#FEF2F2")
        self.c_actual = MetricCard("Actual SepsisLabel=1 Hours", "--", "Retrospective label", THEME_COLORS["success"], "check", "#F0FDF4")
        for c in (self.c_pid, self.c_max_p, self.c_pos_h, self.c_actual):
            c.setMinimumHeight(88)
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Tabs: Hourly Predictions & Risk Trend | Patient Clinical Variables
        tabs = QTabWidget()

        tab_pred = QWidget()
        pred_layout = QVBoxLayout(tab_pred)
        pred_layout.setContentsMargins(10, 10, 10, 10)
        pred_layout.setSpacing(10)
        self.prob_chart = ChartWidget((10.5, 3.4))
        self.prob_chart.setMinimumHeight(290)
        pred_layout.addWidget(self.prob_chart)

        self.pred_model = PandasTableModel(highlight_missing=False, highlight_sepsis=True)
        self.pred_table = DataTableView()
        self.pred_table.setModel(self.pred_model)
        self.pred_table.setMinimumHeight(250)
        pred_layout.addWidget(self.pred_table)
        tabs.addTab(tab_pred, "Hourly Predictions && Risk Trend")

        tab_clin = QWidget()
        clin_layout = QVBoxLayout(tab_clin)
        clin_layout.setContentsMargins(10, 10, 10, 10)
        self.clin_model = PandasTableModel(highlight_missing=True, highlight_sepsis=True)
        self.clin_table = DataTableView()
        self.clin_table.setModel(self.clin_model)
        self.clin_table.setMinimumHeight(480)
        clin_layout.addWidget(self.clin_table)
        tabs.addTab(tab_clin, "Patient Clinical Variables")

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

    def _on_patient_only_loaded(self, pat_df: pd.DataFrame) -> None:
        self.load_only_btn.setEnabled(True)
        pid = str(pat_df["PatientID"].iloc[0])
        ds = str(pat_df["Dataset"].iloc[0])
        self.c_pid.set_value(pid, f"{ds} ({len(pat_df)} hrs)")
        self.clin_model.set_dataframe(pat_df)
        self.status_message.emit(f"Loaded {pid} clinical observations ({len(pat_df)} hrs). Click 'Run Prediction' to score.")

    def _on_run_prediction(self) -> None:
        if self._worker is not None and self._worker.isRunning():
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

        self.c_pid.set_value(res["patient_id"], f"{res['dataset']} ({len(pred_df)} hrs)")
        self.c_max_p.set_value(
            f"{res['max_probability']:.4f}",
            f"Mean probability: {res['mean_probability']:.4f}",
        )
        self.c_pos_h.set_value(
            f"{res['positive_hours_predicted']} / {len(pred_df)}",
            f"Threshold = {res['threshold']:.2f}",
        )
        actual_h = res["actual_sepsis_hours"]
        self.c_actual.set_value(
            f"{actual_h}" if actual_h is not None else "N/A",
            "Retrospective PhysioNet label",
        )

        self.pred_model.set_dataframe(pred_df)
        self.clin_model.set_dataframe(pat_df)
        self._render_chart(res)
        self.status_message.emit(f"Prediction complete for {res['patient_id']}.")

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.load_only_btn.setEnabled(True)
        first = err.strip().splitlines()[0]
        QMessageBox.warning(self, "Prediction Error", first)

    def _render_chart(self, res: Dict[str, Any]) -> None:
        df = res["predictions_df"]
        ax = self.prob_chart.clear_and_get_axes()

        hours = df["Hour"].to_numpy()
        probs = df["PredictedProbability"].to_numpy()
        ax.plot(hours, probs, marker="o", markersize=3.5, linewidth=2.2, color=THEME_COLORS["primary"], label="Predicted Probability")
        ax.axhline(res["threshold"], linestyle="--", color=THEME_COLORS["warning"], linewidth=1.4, label=f"Threshold ({res['threshold']:.2f})")

        if "ActualSepsisLabel" in df.columns:
            sep_mask = df["ActualSepsisLabel"].to_numpy() == 1
            if sep_mask.any():
                ax.fill_between(
                    hours,
                    0,
                    1,
                    where=sep_mask,
                    color=THEME_COLORS["danger"],
                    alpha=0.14,
                    label="Actual SepsisLabel=1 (Retrospective)",
                )

        ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"Patient {res['patient_id']} ({res['dataset']}) — Hourly Predicted Sepsis Risk Probability")
        ax.set_xlabel("ICU Hour")
        ax.set_ylabel("Predicted Probability")
        ChartWidget.style_legend(ax, loc="upper left")
        self.prob_chart.draw()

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
