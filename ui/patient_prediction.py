"""Patient-Level Prediction page using the saved preprocessing pipeline and XGBoost model."""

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
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from backend.dataset_manager import filter_patient_index
from backend.export_manager import export_dataframe_csv
from backend.prediction import predict_for_patient
from backend.utils import WorkerThread
from config import PREDICTIONS_DIR, RESEARCH_DISCLAIMER, THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.metric_card import MetricCard


class PatientPredictionPage(QWidget):
    """Run hourly sepsis risk probability inference on individual patient CSV records."""

    status_message = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._last_result: Optional[Dict[str, Any]] = None
        self._worker: Optional[WorkerThread] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title = QLabel("Patient-Level Prediction")
        title.setStyleSheet(f"font-size: 16pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        root.addWidget(title)

        # Mandatory Academic Research Disclaimer Banner
        disc = QFrame()
        disc.setStyleSheet(
            f"background-color: #2A1F0A; border: 1px solid {THEME_COLORS['warning']}; "
            "border-left: 4px solid #F59E0B; border-radius: 6px; padding: 8px;"
        )
        disc_layout = QHBoxLayout(disc)
        disc_layout.setContentsMargins(8, 4, 8, 4)
        disc_lbl = QLabel(RESEARCH_DISCLAIMER)
        disc_lbl.setWordWrap(True)
        disc_lbl.setStyleSheet("color: #FDE68A; font-size: 9pt; font-weight: 600; background: transparent;")
        disc_layout.addWidget(disc_lbl)
        root.addWidget(disc)

        # Controls Bar (2 compact rows so buttons never clip)
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        ctrl_outer = QVBoxLayout(ctrl)
        ctrl_outer.setContentsMargins(12, 10, 12, 10)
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

        self.run_btn = QPushButton("Load && Run Prediction")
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
        self.c_pid = MetricCard("Patient ID", "--", "Dataset", THEME_COLORS["primary"])
        self.c_max_p = MetricCard("Max Predicted Probability", "--", "Mean probability", THEME_COLORS["warning"])
        self.c_pos_h = MetricCard("Hours >= Threshold", "--", "Configured threshold", THEME_COLORS["danger"])
        self.c_actual = MetricCard("Actual SepsisLabel=1 Hours", "--", "Retrospective label", THEME_COLORS["secondary"])
        for c in (self.c_pid, self.c_max_p, self.c_pos_h, self.c_actual):
            c.setMinimumHeight(82)
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Tabs: Risk Probability Chart + Predictions Table | Patient Clinical Variables
        tabs = QTabWidget()

        tab_pred = QWidget()
        pred_layout = QVBoxLayout(tab_pred)
        self.prob_chart = ChartWidget((10.5, 3.3))
        pred_layout.addWidget(self.prob_chart, 1)

        self.pred_model = PandasTableModel(highlight_missing=False, highlight_sepsis=True)
        self.pred_table = DataTableView()
        self.pred_table.setModel(self.pred_model)
        pred_layout.addWidget(self.pred_table, 1)
        tabs.addTab(tab_pred, "Hourly Predictions && Risk Trend")

        tab_clin = QWidget()
        clin_layout = QVBoxLayout(tab_clin)
        self.clin_model = PandasTableModel(highlight_missing=True, highlight_sepsis=True)
        self.clin_table = DataTableView()
        self.clin_table.setModel(self.clin_model)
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
        self.status_message.emit(f"Running XGBoost prediction for {pid} ({ds})...")

        self._worker = WorkerThread(predict_for_patient, ds, pid, threshold=thresh, save_csv=False)
        self._worker.finished_result.connect(self._on_prediction_ready)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_prediction_ready(self, res: Dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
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
        first = err.strip().splitlines()[0]
        QMessageBox.warning(self, "Prediction Error", first)

    def _render_chart(self, res: Dict[str, Any]) -> None:
        df = res["predictions_df"]
        ax = self.prob_chart.clear_and_get_axes()

        hours = df["Hour"].to_numpy()
        probs = df["PredictedProbability"].to_numpy()
        ax.plot(hours, probs, marker="o", markersize=3.5, linewidth=2.0, color=THEME_COLORS["secondary"], label="Predicted Probability")
        ax.axhline(res["threshold"], linestyle="--", color=THEME_COLORS["warning"], linewidth=1.3, label=f"Threshold ({res['threshold']:.2f})")

        if "ActualSepsisLabel" in df.columns:
            sep_mask = df["ActualSepsisLabel"].to_numpy() == 1
            if sep_mask.any():
                ax.fill_between(
                    hours,
                    0,
                    1,
                    where=sep_mask,
                    color=THEME_COLORS["danger"],
                    alpha=0.22,
                    label="Actual SepsisLabel=1 (Retrospective)",
                )

        ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"Patient {res['patient_id']} ({res['dataset']}) — Hourly Predicted Sepsis Risk Probability")
        ax.set_xlabel("ICU Hour")
        ax.set_ylabel("Predicted Probability")
        ax.legend(facecolor="#111C2E", edgecolor=THEME_COLORS["border"], labelcolor=THEME_COLORS["text_main"], fontsize=8.5, loc="upper left")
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
