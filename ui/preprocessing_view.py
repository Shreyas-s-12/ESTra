"""Data Preprocessing and Patient-Level Splitting page for ESTra."""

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
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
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


class PreprocessingPage(QWidget):
    """Configure, validate, and execute patient-level splitting, imputation, and scaling."""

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

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        title = QLabel("Data Preprocessing & Patient-Level Splitting")
        title.setStyleSheet(f"font-size: 16pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        sub = QLabel(
            "Validates schema, splits patients (70% Train / 15% Val / 15% Test) with zero patient leakage, "
            "and fits imputers & scalers strictly on training data."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9.5pt;")
        root.addWidget(title)
        root.addWidget(sub)

        # Configuration Panels
        top_row = QHBoxLayout()

        # Left: Split & Cohort Config
        grp_split = QGroupBox("1. Cohort && Patient-Level Split")
        s_grid = QGridLayout(grp_split)
        s_grid.setSpacing(8)

        s_grid.addWidget(QLabel("Dataset Scope:"), 0, 0)
        self.scope_combo = QComboBox()
        self.scope_combo.addItems(["Combined (A + B)", "Training Set A", "Training Set B"])
        s_grid.addWidget(self.scope_combo, 0, 1)

        s_grid.addWidget(QLabel("Cohort Size:"), 1, 0)
        self.sample_combo = QComboBox()
        self.sample_combo.addItems(list(self.SAMPLE_OPTIONS.keys()))
        self.sample_combo.setCurrentText("5,000 Patients (Stratified)")
        s_grid.addWidget(self.sample_combo, 1, 1)

        s_grid.addWidget(QLabel("Train / Val / Test:"), 2, 0)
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
        s_grid.addLayout(ratio_row, 2, 1)

        s_grid.addWidget(QLabel("Random Seed:"), 3, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(DEFAULT_RANDOM_SEED)
        s_grid.addWidget(self.seed_spin, 3, 1)

        top_row.addWidget(grp_split)

        # Right: Imputation, Scaling & Feature Preparation
        grp_prep = QGroupBox("2. Imputation, Normalization && Feature Prep")
        p_grid = QGridLayout(grp_prep)
        p_grid.setSpacing(8)

        p_grid.addWidget(QLabel("Imputation Method:"), 0, 0)
        self.impute_combo = QComboBox()
        self.impute_combo.addItems(list(self.IMPUTATION_OPTIONS.keys()))
        p_grid.addWidget(self.impute_combo, 0, 1)

        p_grid.addWidget(QLabel("Scaling Method:"), 1, 0)
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(list(self.SCALING_OPTIONS.keys()))
        p_grid.addWidget(self.scale_combo, 1, 1)

        self.miss_ind_cb = QCheckBox("Add binary missingness indicators (<var>_isna)")
        self.miss_ind_cb.setChecked(True)
        p_grid.addWidget(self.miss_ind_cb, 2, 0, 1, 2)

        note_lbl = QLabel(
            "• Forward-fill occurs strictly within each PatientID (never across patients).\n"
            "• SepsisLabel is excluded from predictors; imputer & scaler fit on train only."
        )
        note_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 8.5pt;")
        p_grid.addWidget(note_lbl, 3, 0, 1, 2)

        top_row.addWidget(grp_prep)
        root.addLayout(top_row)

        # Action Bar + Progress
        act_card = QFrame()
        act_card.setObjectName("Card")
        act_layout = QHBoxLayout(act_card)
        act_layout.setContentsMargins(12, 10, 12, 10)
        act_layout.setSpacing(10)

        self.run_btn = QPushButton("Run Validation && Preprocessing")
        self.run_btn.setObjectName("PrimaryBtn")
        self.run_btn.clicked.connect(self._on_run)
        act_layout.addWidget(self.run_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerBtn")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel)
        act_layout.addWidget(self.cancel_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        act_layout.addWidget(self.progress_bar, 1)

        self.progress_lbl = QLabel("Idle")
        self.progress_lbl.setMinimumWidth(220)
        self.progress_lbl.setStyleSheet(f"color: {THEME_COLORS['secondary']};")
        act_layout.addWidget(self.progress_lbl)
        root.addWidget(act_card)

        # KPI Summary Cards
        kpi_row = QHBoxLayout()
        self.card_train = MetricCard("Train Split", "--", "Patients & hours", THEME_COLORS["primary"])
        self.card_val = MetricCard("Validation Split", "--", "Patients & hours", THEME_COLORS["secondary"])
        self.card_test = MetricCard("Test Split (Untouched)", "--", "Patients & hours", THEME_COLORS["success"])
        self.card_feats = MetricCard("Model Input Features", "--", "Excl. SepsisLabel", "#A78BFA")
        for c in (self.card_train, self.card_val, self.card_test, self.card_feats):
            c.setMinimumHeight(82)
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Validation Summary Table + Artifact Log
        self.val_model = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.val_table = DataTableView()
        self.val_table.setModel(self.val_model)
        self.val_table.setMaximumHeight(170)
        root.addWidget(self.val_table)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(120)
        root.addWidget(self.log_box)

    def _load_existing_status(self) -> None:
        if PREPROCESSING_PIPELINE_PATH.is_file() and PREPROCESSED_SPLITS_CACHE_PATH.is_file():
            try:
                _, meta = load_preprocessing_pipeline()
                self._populate_results(meta)
                self.progress_lbl.setText("Saved pipeline loaded")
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
