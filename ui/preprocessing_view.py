"""Workflow-style Data Preprocessing & Patient-Level Splitting page (Premium Light Theme)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from backend.preprocessing import load_preprocessing_pipeline, run_preprocessing_pipeline
from backend.utils import WorkerThread
from config import (
    DEFAULT_RANDOM_SEED,
    PREPROCESSED_SPLITS_CACHE_PATH,
    PREPROCESSING_PIPELINE_PATH,
    THEME_COLORS,
)
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.metric_card import MetricCard
from ui.styles import apply_card_shadow


class PreprocessingPage(QWidget):
    """5-step workflow page for validation, missingness handling, scaling, feature prep, and export."""

    status_message = pyqtSignal(str)
    preprocessing_completed = pyqtSignal(dict)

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
        "None (Recommended for Tree Models)": "none",
        "StandardScaler (Train-Fit Only)": "standard",
        "MinMaxScaler (Train-Fit Only)": "minmax",
    }

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[WorkerThread] = None
        self._build_ui()
        self._load_existing_status()

    @staticmethod
    def _make_step_card(step_num: str, title: str, description: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("Card")
        apply_card_shadow(card)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        badge = QLabel(step_num)
        badge.setFixedWidth(56)
        badge.setStyleSheet(
            f"background-color: {THEME_COLORS['light_blue']}; color: {THEME_COLORS['primary']}; "
            "border: 1px solid #DBEAFE; border-radius: 6px; padding: 3px 6px; font-size: 8pt; font-weight: 700;"
        )
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet(
            f"font-size: 11pt; font-weight: 700; color: {THEME_COLORS['text_main']};"
        )
        hdr.addWidget(badge)
        hdr.addWidget(t_lbl)
        hdr.addStretch()
        lay.addLayout(hdr)

        d_lbl = QLabel(description)
        d_lbl.setWordWrap(True)
        d_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9pt;")
        lay.addWidget(d_lbl)
        return card, lay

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
        root.setSpacing(14)

        title = QLabel("Data Preprocessing Workflow")
        title.setStyleSheet(f"font-size: 19pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        sub = QLabel(
            "Configure reproducible patient-level splitting (70% Train / 15% Val / 15% Test), "
            "patient-safe imputation, and train-only normalization."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9.5pt;")
        root.addWidget(title)
        root.addWidget(sub)

        # Row 1: Step 1 (Data Validation & Split) | Step 2 (Missing-Value Handling)
        row1 = QHBoxLayout()
        row1.setSpacing(14)

        c1, l1 = self._make_step_card(
            "STEP 1",
            "Data Validation & Patient Split",
            "Verifies column schema, binary SepsisLabel values, infinities, and splits cohorts by PatientID with zero leakage.",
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
        self.sample_combo.setCurrentText("5,000 Patients (Stratified)")
        g1.addWidget(self.sample_combo, 1, 1)

        g1.addWidget(QLabel("Train / Val / Test:"), 2, 0)
        ratio_row = QHBoxLayout()
        self.train_spin = QDoubleSpinBox()
        self.train_spin.setRange(0.50, 0.85)
        self.train_spin.setSingleStep(0.05)
        self.train_spin.setValue(0.70)
        self.val_spin = QDoubleSpinBox()
        self.val_spin.setRange(0.05, 0.30)
        self.val_spin.setSingleStep(0.05)
        self.val_spin.setValue(0.15)
        self.test_spin = QDoubleSpinBox()
        self.test_spin.setRange(0.05, 0.30)
        self.test_spin.setSingleStep(0.05)
        self.test_spin.setValue(0.15)
        ratio_row.addWidget(self.train_spin)
        ratio_row.addWidget(self.val_spin)
        ratio_row.addWidget(self.test_spin)
        g1.addLayout(ratio_row, 2, 1)

        g1.addWidget(QLabel("Random Seed:"), 3, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(DEFAULT_RANDOM_SEED)
        g1.addWidget(self.seed_spin, 3, 1)
        l1.addLayout(g1)
        row1.addWidget(c1, 1)

        c2, l2 = self._make_step_card(
            "STEP 2",
            "Missing-Value Handling",
            "Imputation is fit strictly on the training split. Sequence forward-fill never crosses patient boundaries.",
        )
        g2 = QGridLayout()
        g2.setSpacing(8)
        g2.addWidget(QLabel("Imputation Method:"), 0, 0)
        self.impute_combo = QComboBox()
        self.impute_combo.addItems(list(self.IMPUTATION_OPTIONS.keys()))
        g2.addWidget(self.impute_combo, 0, 1)

        note2 = QLabel(
            "High-missingness labs are retained intentionally rather than discarded blindly, "
            "as measurement sparsity reflects clinical ordering patterns."
        )
        note2.setWordWrap(True)
        note2.setStyleSheet(f"color: {THEME_COLORS['text_muted']}; font-size: 8.5pt;")
        g2.addWidget(note2, 1, 0, 1, 2)
        l2.addLayout(g2)
        l2.addStretch()
        row1.addWidget(c2, 1)
        root.addLayout(row1)

        # Row 2: Step 3 (Normalization) | Step 4 (Feature Preparation)
        row2 = QHBoxLayout()
        row2.setSpacing(14)

        c3, l3 = self._make_step_card(
            "STEP 3",
            "Normalization",
            "Optional feature scaling fitted strictly on training observations and applied to validation and test splits.",
        )
        g3 = QGridLayout()
        g3.setSpacing(8)
        g3.addWidget(QLabel("Scaling Method:"), 0, 0)
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(list(self.SCALING_OPTIONS.keys()))
        g3.addWidget(self.scale_combo, 0, 1)
        l3.addLayout(g3)
        l3.addStretch()
        row2.addWidget(c3, 1)

        c4, l4 = self._make_step_card(
            "STEP 4",
            "Feature Preparation",
            "Separates the 40 clinical inputs from SepsisLabel while preserving PatientID and Hour metadata.",
        )
        self.miss_ind_cb = QCheckBox("Generate binary missingness indicators (<var>_isna)")
        self.miss_ind_cb.setChecked(True)
        l4.addWidget(self.miss_ind_cb)
        note4 = QLabel("Target leakage guard enabled: SepsisLabel is verified absent from all model input matrices.")
        note4.setWordWrap(True)
        note4.setStyleSheet(f"color: {THEME_COLORS['text_muted']}; font-size: 8.5pt;")
        l4.addWidget(note4)
        l4.addStretch()
        row2.addWidget(c4, 1)
        root.addLayout(row2)

        # Step 5: Processed Dataset & Execution
        c5, l5 = self._make_step_card(
            "STEP 5",
            "Processed Dataset & Saved Pipeline",
            "Run the end-to-end preprocessing pipeline to generate reusable Joblib transformers and split tensors.",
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

        self.progress_lbl = QLabel("Idle")
        self.progress_lbl.setMinimumWidth(220)
        self.progress_lbl.setStyleSheet(
            f"background-color: {THEME_COLORS['light_blue']}; color: {THEME_COLORS['primary']}; "
            "border: 1px solid #DBEAFE; border-radius: 10px; padding: 4px 10px; font-weight: 600;"
        )
        act_row.addWidget(self.progress_lbl)
        l5.addLayout(act_row)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.card_train = MetricCard("Train Split", "--", "Patients & hours", THEME_COLORS["primary"], "users", THEME_COLORS["light_blue"])
        self.card_val = MetricCard("Validation Split", "--", "Patients & hours", THEME_COLORS["secondary"], "database", THEME_COLORS["light_blue"])
        self.card_test = MetricCard("Test Split (Untouched)", "--", "Patients & hours", THEME_COLORS["success"], "check", "#F0FDF4")
        self.card_feats = MetricCard("Model Input Features", "--", "Excl. SepsisLabel", THEME_COLORS["primary"], "preprocessing", THEME_COLORS["light_blue"])
        for c in (self.card_train, self.card_val, self.card_test, self.card_feats):
            kpi_row.addWidget(c)
        l5.addLayout(kpi_row)

        self.val_model = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.val_table = DataTableView()
        self.val_table.setModel(self.val_model)
        self.val_table.setMinimumHeight(140)
        self.val_table.setMaximumHeight(175)
        l5.addWidget(self.val_table)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(105)
        l5.addWidget(self.log_box)

        root.addWidget(c5)

    def _load_existing_status(self) -> None:
        if PREPROCESSING_PIPELINE_PATH.is_file() and PREPROCESSED_SPLITS_CACHE_PATH.is_file():
            try:
                _, meta = load_preprocessing_pipeline()
                self._populate_results(meta)
                self.progress_lbl.setText("Saved pipeline ready")
            except Exception:  # noqa: BLE001
                pass

    def _on_run(self) -> None:
        tr, va, te = self.train_spin.value(), self.val_spin.value(), self.test_spin.value()
        if abs((tr + va + te) - 1.0) > 1e-3:
            QMessageBox.warning(
                self,
                "Invalid Split Ratios",
                f"Train + Val + Test ratios must sum to 1.0 (currently {tr + va + te:.2f}).",
            )
            return

        if self._worker is not None and self._worker.isRunning():
            return

        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.progress_lbl.setText("Starting preprocessing...")

        scope = self.scope_combo.currentText()
        max_pat = self.SAMPLE_OPTIONS[self.sample_combo.currentText()]
        imp = self.IMPUTATION_OPTIONS[self.impute_combo.currentText()]
        scl = self.SCALING_OPTIONS[self.scale_combo.currentText()]
        miss_ind = self.miss_ind_cb.isChecked()
        seed = self.seed_spin.value()

        self._worker = WorkerThread(
            run_preprocessing_pipeline,
            dataset_scope=scope,
            max_patients=max_pat,
            train_ratio=tr,
            val_ratio=va,
            test_ratio=te,
            random_state=seed,
            imputation_strategy=imp,
            scaling_strategy=scl,
            include_missing_indicators=miss_ind,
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
            self.progress_lbl.setText("Cancelling...")

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.progress_lbl.setText(msg)
        self.status_message.emit(msg)

    def _on_finished(self, meta: Dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.progress_lbl.setText(f"Completed in {meta['elapsed_seconds']}s")
        self._populate_results(meta)
        self.preprocessing_completed.emit(meta)
        self.status_message.emit("Preprocessing pipeline saved and ready for XGBoost training.")

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        first = err.strip().splitlines()[0]
        self.progress_lbl.setText(f"Failed: {first}")
        QMessageBox.warning(self, "Preprocessing Error", first)

    def _populate_results(self, meta: Dict[str, Any]) -> None:
        ss = meta.get("split_summary", {})
        if ss:
            tr = ss["train"]
            va = ss["val"]
            te = ss["test"]
            self.card_train.set_value(f"{tr['patients']:,} pts", f"{tr['observations']:,} obs ({tr['sepsis_obs']:,} pos)")
            self.card_val.set_value(f"{va['patients']:,} pts", f"{va['observations']:,} obs ({va['sepsis_obs']:,} pos)")
            self.card_test.set_value(f"{te['patients']:,} pts", f"{te['observations']:,} obs ({te['sepsis_obs']:,} pos)")

        self.card_feats.set_value(
            f"{meta.get('feature_count', '--')}",
            f"Impute: {meta.get('imputation_strategy')} | Scale: {meta.get('scaling_strategy')}",
        )

        val_dict = meta.get("validation", {})
        rows = []
        for sp in ("train", "val", "test"):
            if sp in val_dict and sp in ss:
                v = val_dict[sp]
                s = ss[sp]
                rows.append(
                    {
                        "Split": sp.upper(),
                        "Patients": s["patients"],
                        "Sepsis Patients": s["sepsis_patients"],
                        "Observations": v["rows"],
                        "Sepsis+ Obs": v["sepsis_positive_rows"],
                        "Raw Missing %": v["missing_pct"],
                        "Inf Values": v["infinite_values"],
                        "Duplicate Rows": v["duplicate_patient_hours"],
                        "SepsisLabel Valid": v["sepsis_label_valid"],
                    }
                )
        self.val_model.set_dataframe(pd.DataFrame(rows))

        self.log_box.setPlainText(
            f"Saved Pipeline: {PREPROCESSING_PIPELINE_PATH}\n"
            f"Saved Split Cache: {PREPROCESSED_SPLITS_CACHE_PATH}\n"
            f"Scope: {meta.get('dataset_scope')} | Max Patients: {meta.get('max_patients') or 'All'} | Seed: {meta.get('random_state')}\n"
            f"Imputation: {meta.get('imputation_strategy')} | Scaling: {meta.get('scaling_strategy')} | Missing Indicators: {meta.get('include_missing_indicators')}"
        )
