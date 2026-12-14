"""DATA PIPELINE STUDIO — Complete preprocessing UI with analysis, reports, and export."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any, Dict, Optional

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from backend.data_split import validate_split_ratios
from backend.dataset_manager import get_preprocessed_dataset_status
from backend.preprocessing import (
    analyze_initial_dataset_only,
    load_preprocessing_pipeline,
    run_preprocessing_pipeline,
)
from backend.utils import WorkerThread
from config import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_SPLIT_RATIOS,
    IMPUTER_PATH,
    INITIAL_MISSING_CSV,
    INITIAL_MISSING_XLSX,
    PREPROCESSED_SPLITS_CACHE_PATH,
    PREPROCESSING_META_PATH,
    PREPROCESSING_PIPELINE_PATH,
    PREPROCESSING_REPORT_CSV,
    PREPROCESSING_REPORT_XLSX,
    PREPROCESSING_SUMMARY_TXT,
    PROCESSED_TEST_DIR,
    PROCESSED_TRAIN_DIR,
    SCALER_PATH,
    SPLITS_TEST_A_DIR,
    SPLITS_TEST_B_DIR,
    SPLITS_TRAIN_A_DIR,
    SPLITS_TRAIN_B_DIR,
    THEME_COLORS,
)
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.metric_card import MetricCard
from ui.theme.components import PipelineStepStrip, SectionHeader, StatusPill
from ui.theme.light_theme import apply_panel_shadow


class _NoWheelDoubleSpinBox(QDoubleSpinBox):
    """DoubleSpinBox that ignores accidental mouse-wheel scrolls when unfocused inside a QScrollArea."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:  # noqa: ANN001
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class ReportPreviewDialog(QDialog):
    """Clean light-theme dialog to inspect generated CSV/TXT reports."""

    def __init__(
        self,
        title: str,
        subtitle: str,
        df: Optional[pd.DataFrame] = None,
        text_content: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(980, 620)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        sub_lbl = QLabel(subtitle)
        sub_lbl.setWordWrap(True)
        sub_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9pt;")
        lay.addWidget(sub_lbl)

        if text_content and df is not None:
            tabs = QTabWidget()
            txt_box = QTextEdit()
            txt_box.setReadOnly(True)
            txt_box.setPlainText(text_content)
            txt_box.setStyleSheet("font-family: Consolas, 'Courier New', monospace; font-size: 9pt;")
            tabs.addTab(txt_box, "Summary Report")

            tbl = DataTableView()
            tbl.setModel(PandasTableModel(df, highlight_missing=False, highlight_sepsis=False))
            tabs.addTab(tbl, "Before/After Table")
            lay.addWidget(tabs, 1)
        elif df is not None:
            tbl = DataTableView()
            tbl.setModel(PandasTableModel(df, highlight_missing=False, highlight_sepsis=False))
            lay.addWidget(tbl, 1)
        else:
            txt_box = QTextEdit()
            txt_box.setReadOnly(True)
            txt_box.setPlainText(text_content)
            lay.addWidget(txt_box, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setObjectName("PrimaryBtn")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)


class PreprocessingPage(QWidget):
    """Data Pipeline Studio displaying executed preprocessing telemetry, reports, and controls."""

    status_message = pyqtSignal(str)
    preprocessing_completed = pyqtSignal(dict)
    open_processed_in_explorer = pyqtSignal()

    SAMPLE_OPTIONS = {
        "All Patients (Full Cohort)": None,
        "10,000 Patients (Stratified)": 10000,
        "5,000 Patients (Stratified)": 5000,
        "2,000 Patients (Fast Run)": 2000,
        "500 Patients (Quick Test)": 500,
    }

    IMPUTATION_OPTIONS = {
        "Patient Forward-Fill + Train Median": "patient_ffill_then_median",
        "Train Median Imputation": "median",
        "Train Mean Imputation": "mean",
        "None (Keep NaN for Native XGBoost)": "none",
    }

    SCALING_OPTIONS = {
        "StandardScaler (Train-Fit Only)": "standard",
        "MinMaxScaler (Train-Fit Only)": "minmax",
        "None (Unscaled Predictors)": "none",
    }

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[WorkerThread] = None
        self._build_ui()
        self._load_existing_status()

    @staticmethod
    def _make_panel(code: str, title: str, desc: str) -> tuple[QFrame, QVBoxLayout, StatusPill]:
        card = QFrame()
        card.setObjectName("Card")
        apply_panel_shadow(card)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        top = QHBoxLayout()
        c_lbl = QLabel(code)
        c_lbl.setStyleSheet(f"font-size: 8pt; font-weight: 800; color: {THEME_COLORS['primary']};")
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet(f"font-size: 10.5pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        pill = StatusPill("Pending", "neutral")
        top.addWidget(c_lbl)
        top.addWidget(t_lbl)
        top.addStretch()
        top.addWidget(pill)
        lay.addLayout(top)

        d_lbl = QLabel(desc)
        d_lbl.setWordWrap(True)
        d_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 8.8pt;")
        lay.addWidget(d_lbl)
        return card, lay, pill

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
            title="DATA PIPELINE STUDIO",
            subtitle="Sequential patient-safe validation, forward-fill, train-only median imputation, normalization, and CSV export.",
            uppercase_kicker="PREPROCESSING PIPELINE",
        )
        self.analyse_btn = QPushButton("Analyse Dataset")
        self.analyse_btn.clicked.connect(self._on_analyse_dataset)
        self.view_miss_btn = QPushButton("View Missing-Value Report")
        self.view_miss_btn.clicked.connect(self._on_view_missing_report)
        self.view_prep_btn = QPushButton("View Preprocessing Report")
        self.view_prep_btn.clicked.connect(self._on_view_prep_report)
        self.export_proc_btn = QPushButton("Export Processed Dataset")
        self.export_proc_btn.clicked.connect(self._on_export_processed)
        self.open_explorer_btn = QPushButton("Open Processed in Explorer")
        self.open_explorer_btn.setObjectName("PrimaryBtn")
        self.open_explorer_btn.clicked.connect(self._on_open_in_explorer)

        for b in (
            self.analyse_btn,
            self.view_miss_btn,
            self.view_prep_btn,
            self.export_proc_btn,
            self.open_explorer_btn,
        ):
            hdr.actions_layout.addWidget(b)
        root.addWidget(hdr)

        # Horizontal 5-Stage Pipeline Strip
        self.pipeline_strip = PipelineStepStrip(
            [
                ("01", "Data Validation"),
                ("02", "Missing Value Handling"),
                ("03", "Normalization"),
                ("04", "Feature Preparation"),
                ("05", "Model-Ready Dataset"),
            ]
        )
        root.addWidget(self.pipeline_strip)

        # Executed Pipeline Telemetry KPI Panels
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.card_patients = MetricCard("Patients / Obs Processed", "--", "Dataset splits", THEME_COLORS["primary"], "users", THEME_COLORS["light_blue"])
        self.card_init_miss = MetricCard("Initial Missing %", "--", "Raw clinical predictors", THEME_COLORS["warning"], "alert", "#FFFBEB")
        self.card_final_miss = MetricCard("Remaining Missing %", "--", "Post-imputation check", THEME_COLORS["success"], "check", "#F0FDF4")
        self.card_methods = MetricCard("Imputation & Scaling", "--", "Fit on train split only", THEME_COLORS["cyan"], "preprocessing", THEME_COLORS["light_cyan"])
        for c in (self.card_patients, self.card_init_miss, self.card_final_miss, self.card_methods):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Detailed Configuration Panels (Stages 01..04)
        row1 = QHBoxLayout()
        row1.setSpacing(12)

        c1, l1, self.p1 = self._make_panel(
            "01 —",
            "Data Validation & 70:30 Patient Split",
            "Checks schema, target integrity, infinities, chronological order, and builds 70:30 patient-level splits preserving A & B.",
        )
        g1 = QGridLayout()
        g1.setSpacing(8)
        g1.addWidget(QLabel("Dataset Scope:"), 0, 0)
        self.scope_combo = QComboBox()
        self.scope_combo.addItems(["Combined (A + B)", "Training Set A", "Training Set B"])
        g1.addWidget(self.scope_combo, 0, 1)

        g1.addWidget(QLabel("Cohort Size:"), 1, 0)
        self.sample_combo = QComboBox()
        self.sample_combo.addItems(list(self.SAMPLE_OPTIONS.keys()))
        self.sample_combo.setCurrentText("All Patients (Full Cohort)")
        g1.addWidget(self.sample_combo, 1, 1)

        g1.addWidget(QLabel("Train / Test (70:30):"), 2, 0)
        rr = QHBoxLayout()
        rr.setSpacing(6)
        self.train_spin = _NoWheelDoubleSpinBox()
        self.train_spin.setRange(0.10, 0.95)
        self.train_spin.setSingleStep(0.05)
        self.train_spin.setDecimals(2)
        self.train_spin.setValue(DEFAULT_SPLIT_RATIOS["train"])
        self.test_spin = _NoWheelDoubleSpinBox()
        self.test_spin.setRange(0.05, 0.90)
        self.test_spin.setSingleStep(0.05)
        self.test_spin.setDecimals(2)
        self.test_spin.setValue(DEFAULT_SPLIT_RATIOS["test"])

        self.reset_ratios_btn = QPushButton("Reset 70/30")
        self.reset_ratios_btn.setToolTip("Reset Train / Test ratios to centralized 0.70 / 0.30 defaults")
        self.reset_ratios_btn.clicked.connect(self._reset_default_ratios)

        for sp_box in (self.train_spin, self.test_spin):
            sp_box.valueChanged.connect(self._on_split_ratios_changed)
            rr.addWidget(sp_box)
        rr.addWidget(self.reset_ratios_btn)
        g1.addLayout(rr, 2, 1)

        self.ratio_status_lbl = QLabel()
        self.ratio_status_lbl.setWordWrap(True)
        g1.addWidget(self.ratio_status_lbl, 3, 1)

        g1.addWidget(QLabel("Random Seed:"), 4, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(DEFAULT_RANDOM_SEED)
        g1.addWidget(self.seed_spin, 4, 1)
        l1.addLayout(g1)
        self._on_split_ratios_changed()
        row1.addWidget(c1, 1)

        c2, l2, self.p2 = self._make_panel(
            "02 —",
            "Missing Value Handling",
            "Patient-level forward-fill followed by training-split median imputation (never across patients).",
        )
        g2 = QGridLayout()
        g2.setSpacing(8)
        g2.addWidget(QLabel("Imputation Method:"), 0, 0)
        self.impute_combo = QComboBox()
        self.impute_combo.addItems(list(self.IMPUTATION_OPTIONS.keys()))
        g2.addWidget(self.impute_combo, 0, 1)
        n2 = QLabel("All 40 clinical variables are retained; SepsisLabel is never imputed.")
        n2.setWordWrap(True)
        n2.setStyleSheet(f"color: {THEME_COLORS['text_muted']}; font-size: 8.3pt;")
        g2.addWidget(n2, 1, 0, 1, 2)
        l2.addLayout(g2)
        l2.addStretch()
        row1.addWidget(c2, 1)
        root.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(12)

        c3, l3, self.p3 = self._make_panel(
            "03 —",
            "Normalization",
            "Fits StandardScaler (or MinMaxScaler) strictly on imputed training clinical predictors.",
        )
        g3 = QGridLayout()
        g3.setSpacing(8)
        g3.addWidget(QLabel("Scaling Method:"), 0, 0)
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(list(self.SCALING_OPTIONS.keys()))
        self.scale_combo.setCurrentText("StandardScaler (Train-Fit Only)")
        g3.addWidget(self.scale_combo, 0, 1)
        l3.addLayout(g3)
        l3.addStretch()
        row2.addWidget(c3, 1)

        c4, l4, self.p4 = self._make_panel(
            "04 —",
            "Feature Preparation",
            "Separates predictors from SepsisLabel while retaining PatientID, Hour, and Dataset metadata.",
        )
        self.miss_ind_cb = QCheckBox("Include binary missingness indicators (<var>_isna)")
        self.miss_ind_cb.setChecked(True)
        l4.addWidget(self.miss_ind_cb)
        n4 = QLabel("Target leakage guard: SepsisLabel is excluded from scaling and input feature matrices.")
        n4.setWordWrap(True)
        n4.setStyleSheet(f"color: {THEME_COLORS['text_muted']}; font-size: 8.3pt;")
        l4.addWidget(n4)
        l4.addStretch()
        row2.addWidget(c4, 1)
        root.addLayout(row2)

        # Stage 05: Execution & Verification Summary
        c5, l5, self.p5 = self._make_panel(
            "05 —",
            "Model-Ready Dataset & Split Export",
            "Execute preprocessing across batches, export A/B splits + zero-NaN processed CSVs, and verify outputs.",
        )
        act_row = QHBoxLayout()
        act_row.setSpacing(10)
        self.run_btn = QPushButton("Start Preprocessing")
        self.run_btn.setObjectName("PrimaryBtn")
        self.run_btn.clicked.connect(self._on_run)
        act_row.addWidget(self.run_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerBtn")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel)
        act_row.addWidget(self.cancel_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        act_row.addWidget(self.progress_bar, 1)

        self.exec_pill = StatusPill("Idle", "neutral")
        act_row.addWidget(self.exec_pill)
        l5.addLayout(act_row)

        self.val_model = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.val_table = DataTableView()
        self.val_table.setModel(self.val_model)
        self.val_table.setMinimumHeight(135)
        self.val_table.setMaximumHeight(170)
        l5.addWidget(self.val_table)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(115)
        l5.addWidget(self.log_box)
        root.addWidget(c5)

        self._step_pills = [self.p1, self.p2, self.p3, self.p4, self.p5]

    def _set_stage(self, idx: int, text: str, kind: str) -> None:
        self.pipeline_strip.set_step_state(idx, text, kind)
        self._step_pills[idx].set_state(text, kind)

    def _set_controls_busy(self, busy: bool) -> None:
        self.run_btn.setEnabled(not busy)
        self.analyse_btn.setEnabled(not busy)
        self.export_proc_btn.setEnabled(not busy)
        self.open_explorer_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    @staticmethod
    def _verify_outputs_on_disk(meta: Dict[str, Any]) -> bool:
        """Confirm processed split CSV files and saved artifacts actually exist on disk."""
        st = get_preprocessed_dataset_status()
        ver = meta.get("verification", {})
        expected_written = int(ver.get("written_files", 0))
        return (
            bool(ver.get("passed"))
            and ver.get("post_nan_count", -1) == 0
            and ver.get("post_inf_count", -1) == 0
            and st["available"]
            and st["total_files"] > 0
            and (expected_written == 0 or st["total_files"] == expected_written)
        )

    def _reset_default_ratios(self) -> None:
        for box, val in (
            (self.train_spin, DEFAULT_SPLIT_RATIOS["train"]),
            (self.test_spin, DEFAULT_SPLIT_RATIOS["test"]),
        ):
            box.blockSignals(True)
            box.setValue(val)
            box.blockSignals(False)
        self._on_split_ratios_changed()

    def _on_split_ratios_changed(self) -> None:
        tr = self.train_spin.value()
        te = self.test_spin.value()
        total = tr + te
        pct_txt = f"{tr * 100:.0f}% Train / {te * 100:.0f}% Test"
        try:
            validate_split_ratios(tr, te)
            self.ratio_status_lbl.setText(f"Configured: {pct_txt}  •  Sum = {total:.2f} (Valid)")
            self.ratio_status_lbl.setStyleSheet(
                f"color: {THEME_COLORS['success']}; font-size: 8.3pt; font-weight: 600;"
            )
        except ValueError:
            self.ratio_status_lbl.setText(
                f"Configured: {pct_txt}  •  Sum = {total:.2f} (Must equal 1.00)"
            )
            self.ratio_status_lbl.setStyleSheet(
                f"color: {THEME_COLORS['danger']}; font-size: 8.3pt; font-weight: 600;"
            )

    def _load_existing_status(self) -> None:
        if PREPROCESSING_PIPELINE_PATH.is_file() and PREPROCESSED_SPLITS_CACHE_PATH.is_file():
            try:
                _, meta = load_preprocessing_pipeline()
                sr = meta.get("split_ratios", {})
                if sr and "test" in sr and "val" not in sr:
                    try:
                        tr, te = validate_split_ratios(
                            sr.get("train", DEFAULT_SPLIT_RATIOS["train"]),
                            sr.get("test", DEFAULT_SPLIT_RATIOS["test"]),
                        )
                        for box, val in ((self.train_spin, tr), (self.test_spin, te)):
                            box.blockSignals(True)
                            box.setValue(val)
                            box.blockSignals(False)
                        self._on_split_ratios_changed()
                    except ValueError:
                        pass
                self._populate_results(meta)
                if self._verify_outputs_on_disk(meta) and "val" not in sr:
                    for i in range(5):
                        self._set_stage(i, "Verified", "success")
                    self.exec_pill.set_state(
                        f"Executed & Verified ({meta.get('executed_at', '')})", "success"
                    )
                else:
                    for i in range(5):
                        self._set_stage(i, "Update Needed", "warning")
                    self.exec_pill.set_state("Run 70:30 Split & Preprocessing", "warning")
            except Exception:  # noqa: BLE001
                pass

    def _on_analyse_dataset(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._set_controls_busy(True)
        self.progress_bar.setValue(0)
        self.exec_pill.set_state("Analysing Raw CSVs...", "info")
        self._worker = WorkerThread(analyze_initial_dataset_only, pass_callbacks=True)
        self._worker.progress_changed.connect(self._on_analyse_progress)
        self._worker.finished_result.connect(self._on_analyse_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_analyse_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_message.emit(msg)

    def _on_analyse_finished(self, missing_df: pd.DataFrame) -> None:
        self._set_controls_busy(False)
        self.progress_bar.setValue(100)
        tot_obs = int(missing_df["total_observations"].iloc[0]) if not missing_df.empty else 0
        tot_miss = int(missing_df["missing_observations"].sum()) if not missing_df.empty else 0
        tot_cells = tot_obs * len(missing_df)
        pct = round(100.0 * tot_miss / tot_cells, 4) if tot_cells else 0.0
        self.card_init_miss.set_value(f"{pct:.2f}%", f"{tot_miss:,} missing cells")
        self.exec_pill.set_state("Analysis Complete", "success")
        QMessageBox.information(
            self,
            "Dataset Analysis Complete",
            f"Analysed {tot_obs:,} hourly observations across {len(missing_df)} predictors.\n"
            f"Initial missingness: {tot_miss:,} cells ({pct:.4f}%).\n"
            f"Saved CSV/Excel/Plot to results/reports/ and results/figures/.",
        )

    def _on_run(self) -> None:
        try:
            tr, te = validate_split_ratios(
                self.train_spin.value(),
                self.test_spin.value(),
            )
        except ValueError as exc:
            self._on_split_ratios_changed()
            QMessageBox.warning(self, "Invalid Split Ratios", str(exc))
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self._set_controls_busy(True)
        self.progress_bar.setValue(0)
        self.exec_pill.set_state("Running Pipeline...", "info")
        for i in range(5):
            self._set_stage(i, "Queued", "neutral")

        self._worker = WorkerThread(
            run_preprocessing_pipeline,
            dataset_scope=self.scope_combo.currentText(),
            max_patients=self.SAMPLE_OPTIONS[self.sample_combo.currentText()],
            train_ratio=tr,
            test_ratio=te,
            random_state=self.seed_spin.value(),
            imputation_strategy=self.IMPUTATION_OPTIONS[self.impute_combo.currentText()],
            scaling_strategy=self.SCALING_OPTIONS[self.scale_combo.currentText()],
            include_missing_indicators=self.miss_ind_cb.isChecked(),
            write_processed_csvs=True,
            export_split_folders=True,
            pass_callbacks=True,
        )
        self._worker.progress_changed.connect(self._on_progress)
        self._worker.finished_result.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            self.cancel_btn.setEnabled(False)
            self.exec_pill.set_state("Cancelling...", "warning")

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.exec_pill.set_state(f"{pct}% • Processing", "info")
        self.status_message.emit(msg)

        if pct < 42:
            self._set_stage(0, "Running", "info")
        elif pct < 45:
            self._set_stage(0, "Done", "success")
            self._set_stage(1, "Fitting", "info")
            self._set_stage(2, "Fitting", "info")
        elif pct < 92:
            self._set_stage(1, "Running", "info")
            self._set_stage(2, "Running", "info")
            self._set_stage(3, "Running", "info")
        else:
            self._set_stage(1, "Done", "success")
            self._set_stage(2, "Done", "success")
            self._set_stage(3, "Done", "success")
            self._set_stage(4, "Verifying", "info")

    def _on_finished(self, meta: Dict[str, Any]) -> None:
        self._set_controls_busy(False)
        self.progress_bar.setValue(100)
        if self._verify_outputs_on_disk(meta):
            for i in range(5):
                self._set_stage(i, "Verified", "success")
            self.exec_pill.set_state(f"Verified ({meta['elapsed_seconds']}s)", "success")
        else:
            self._set_stage(4, "Missing Files", "warning")
            self.exec_pill.set_state("Verification Failed / Missing Files", "warning")

        self._populate_results(meta)
        self.preprocessing_completed.emit(meta)
        self.status_message.emit("Data Pipeline Studio finished and verified processed CSVs.")

    def _on_open_in_explorer(self) -> None:
        st = get_preprocessed_dataset_status()
        if not st["available"]:
            QMessageBox.information(
                self,
                "Preprocessed Files Not Found",
                "Processed patient CSVs were not found on disk. Click 'Start Preprocessing' first.",
            )
            return
        self.open_processed_in_explorer.emit()

    def _on_failed(self, err: str) -> None:
        self._set_controls_busy(False)
        first = err.strip().splitlines()[0]
        self.exec_pill.set_state("Failed", "danger")
        QMessageBox.warning(self, "Preprocessing Error", first)

    def _populate_results(self, meta: Dict[str, Any]) -> None:
        ss = meta.get("split_summary", {})
        tot_pat = meta.get("total_patients", sum(s.get("patients", 0) for s in ss.values() if isinstance(s, dict) and "patients" in s))
        tot_obs = meta.get("total_observations", sum(s.get("observations", 0) for s in ss.values() if isinstance(s, dict) and "observations" in s))

        split_desc = (
            f"Train {ss['train']['patients']:,} / Test {ss['test']['patients']:,}"
            if "train" in ss and "test" in ss
            else ""
        )
        self.card_patients.set_value(f"{tot_pat:,} pts", f"{tot_obs:,} obs • {split_desc}")

        init_pct = meta.get("initial_missing_pct", 0.0)
        init_cells = meta.get("initial_missing_cells", 0)
        ff_pct = meta.get("after_ffill_missing_pct", 0.0)
        self.card_init_miss.set_value(
            f"{init_pct:.2f}%",
            f"{init_cells:,} raw -> {ff_pct:.2f}% post-ffill",
        )

        ver = meta.get("verification", {})
        post_pct = ver.get("post_missing_pct", 0.0)
        post_nan = ver.get("post_nan_count", 0)
        self.card_final_miss.set_value(
            f"{post_pct:.2f}%",
            f"Remaining NaN={post_nan:,} | Inf={ver.get('post_inf_count', 0)}",
        )

        self.card_methods.set_value(
            f"{meta.get('feature_count', '--')} feats",
            f"{meta.get('imputation_strategy')} | {meta.get('scaling_strategy')}",
        )

        sr = meta.get("split_ratios", DEFAULT_SPLIT_RATIOS)
        ratio_txt = f"{int(round(float(sr.get('train', 0.70)) * 100))}/{int(round(float(sr.get('test', 0.30)) * 100))}"
        rows = []
        by_src = ss.get("by_source", {})
        if by_src:
            for ds_name in ("Training Set A", "Training Set B"):
                blk = by_src.get(ds_name, {})
                orig_tot = max(1, int(blk.get("original", {}).get("patients", 0)))
                for sp, lbl in (("train", "TRAIN"), ("test", "TEST")):
                    s = blk.get(sp, {})
                    if s:
                        act_pct = round(100.0 * s["patients"] / orig_tot, 2)
                        rows.append(
                            {
                                "Source": ds_name,
                                "Split": lbl,
                                "Patients": s["patients"],
                                "Source %": f"{act_pct:.2f}%",
                                "Sepsis+ Pts": s["sepsis_patients"],
                                "Observations": s["observations"],
                                "Sepsis+ Obs": s["sepsis_obs"],
                            }
                        )
        for sp in ("train", "test"):
            if sp in ss:
                s = ss[sp]
                cfg_r = float(sr.get(sp, DEFAULT_SPLIT_RATIOS[sp]))
                act_pct = round(100.0 * s["patients"] / tot_pat, 2) if tot_pat else 0.0
                rows.append(
                    {
                        "Source": "Combined (A + B)",
                        "Split": f"{sp.upper()} ({cfg_r * 100:.0f}%)",
                        "Patients": s["patients"],
                        "Source %": f"{act_pct:.2f}%",
                        "Sepsis+ Pts": s["sepsis_patients"],
                        "Observations": s["observations"],
                        "Sepsis+ Obs": s["sepsis_obs"],
                    }
                )
        self.val_model.set_dataframe(pd.DataFrame(rows))

        val_s = meta.get("validation_summary", {})
        self.log_box.setPlainText(
            f"Configured Split Ratios: {ratio_txt} (Train={sr.get('train', 0.70):.2f}, Test={sr.get('test', 0.30):.2f})\n"
            f"Split Folders: {SPLITS_TRAIN_A_DIR} | {SPLITS_TEST_A_DIR} | {SPLITS_TRAIN_B_DIR} | {SPLITS_TEST_B_DIR}\n"
            f"Processed CSVs: {PROCESSED_TRAIN_DIR} | {PROCESSED_TEST_DIR}\n"
            f"Saved Artifacts: {IMPUTER_PATH} | {SCALER_PATH} | {PREPROCESSING_META_PATH}\n"
            f"Validation: schema_errors={val_s.get('schema_error_files', 0)}, inf_handled={val_s.get('total_infinite_values', 0)}, "
            f"duplicates={val_s.get('total_duplicate_rows', 0)}, non_monotonic={val_s.get('non_monotonic_patients', 0)}\n"
            f"Verification Passed: {ver.get('passed', False)} (written_files={ver.get('written_files', 0):,}, post_nan={post_nan})"
        )

    def _on_view_missing_report(self) -> None:
        if not INITIAL_MISSING_CSV.is_file():
            QMessageBox.information(
                self, "Report Not Found", "Run 'Analyse Dataset' or 'Start Preprocessing' first."
            )
            return
        df = pd.read_csv(INITIAL_MISSING_CSV)
        dlg = ReportPreviewDialog(
            "Initial Missing-Value Report",
            f"Source CSV: {INITIAL_MISSING_CSV}\nExcel Workbook: {INITIAL_MISSING_XLSX}",
            df=df,
            parent=self,
        )
        dlg.exec()

    def _on_view_prep_report(self) -> None:
        if not PREPROCESSING_SUMMARY_TXT.is_file() and not PREPROCESSING_REPORT_CSV.is_file():
            QMessageBox.information(
                self, "Report Not Found", "Run 'Start Preprocessing' first to generate the preprocessing report."
            )
            return
        txt = PREPROCESSING_SUMMARY_TXT.read_text(encoding="utf-8") if PREPROCESSING_SUMMARY_TXT.is_file() else ""
        df = pd.read_csv(PREPROCESSING_REPORT_CSV) if PREPROCESSING_REPORT_CSV.is_file() else None
        dlg = ReportPreviewDialog(
            "ESTra Preprocessing Report",
            f"Excel Report: {PREPROCESSING_REPORT_XLSX}\nSummary TXT: {PREPROCESSING_SUMMARY_TXT}",
            df=df,
            text_content=txt,
            parent=self,
        )
        dlg.exec()

    def _on_export_processed(self) -> None:
        if not PREPROCESSING_REPORT_XLSX.is_file():
            QMessageBox.information(
                self, "No Processed Dataset", "Run 'Start Preprocessing' before exporting."
            )
            return
        target_dir = QFileDialog.getExistingDirectory(
            self, "Select Export Destination Folder", str(Path.home())
        )
        if not target_dir:
            return
        out_root = Path(target_dir) / "ESTra_Processed_Export"
        out_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PREPROCESSING_REPORT_XLSX, out_root / "preprocessing_report.xlsx")
        shutil.copy2(PREPROCESSING_REPORT_CSV, out_root / "preprocessing_report.csv")
        shutil.copy2(PREPROCESSING_SUMMARY_TXT, out_root / "preprocessing_summary.txt")
        shutil.copy2(IMPUTER_PATH, out_root / "imputer.joblib")
        shutil.copy2(SCALER_PATH, out_root / "scaler.joblib")
        QMessageBox.information(
            self,
            "Export Complete",
            f"Exported preprocessing reports and fitted imputer/scaler to:\n{out_root}\n\n"
            f"70:30 Split Folders:\n• {SPLITS_TRAIN_A_DIR}\n• {SPLITS_TEST_A_DIR}\n"
            f"• {SPLITS_TRAIN_B_DIR}\n• {SPLITS_TEST_B_DIR}",
        )
