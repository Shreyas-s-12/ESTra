"""XGBOOST MODEL LAB — AI model development and training workspace."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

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

from backend.dataset_manager import get_system_status_checks
from backend.preprocessing import load_preprocessing_pipeline
from backend.utils import WorkerThread
from backend.xgboost_model import get_centralized_model_status, train_xgboost_model
from config import (
    DEFAULT_XGBOOST_PARAMS,
    MODEL_METADATA_PATH,
    PREPROCESSED_SPLITS_CACHE_PATH,
    PREPROCESSING_PIPELINE_PATH,
    THEME_COLORS,
    XGBOOST_MODEL_PATH,
    XGBOOST_NATIVE_PATH,
)
from ui.components.chart_widget import ChartWidget
from ui.components.metric_card import MetricCard
from ui.theme.components import SectionHeader, StatusPill
from ui.theme.light_theme import apply_panel_shadow


class ModelTrainingPage(QWidget):
    """XGBoost Model Lab with overview, hyperparameters, dataset telemetry, and event log."""

    status_message = pyqtSignal(str)
    training_completed = pyqtSignal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[WorkerThread] = None
        self._build_ui()
        self._refresh_dataset_split_info()
        self._load_existing_model_info()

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
            title="XGBOOST MODEL LAB",
            subtitle="Baseline machine learning model development and training.",
            uppercase_kicker="AI MODEL DEVELOPMENT",
        )
        self.model_state_pill = StatusPill("Checking Model...", "neutral")
        hdr.actions_layout.addWidget(self.model_state_pill)
        root.addWidget(hdr)

        # Row 1: Model Overview Panel | Hyperparameter Configuration | Dataset Split Info
        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        # Model Overview Panel
        ov_card = QFrame()
        ov_card.setObjectName("Card")
        apply_panel_shadow(ov_card)
        ov_lay = QVBoxLayout(ov_card)
        ov_lay.setContentsMargins(14, 12, 14, 12)
        ov_lay.setSpacing(5)
        oh = QLabel("Model Overview")
        oh.setStyleSheet(f"font-size: 10.5pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        ov_lay.addWidget(oh)
        self.ov_info_lbl = QLabel("Model: ESTra Phase-I XGBoost\nAlgorithm: XGBClassifier (hist)")
        self.ov_info_lbl.setWordWrap(True)
        self.ov_info_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 8.8pt;")
        ov_lay.addWidget(self.ov_info_lbl)
        ov_lay.addStretch()
        top_row.addWidget(ov_card, 2)

        # Dataset Information Panel
        ds_card = QFrame()
        ds_card.setObjectName("Card")
        apply_panel_shadow(ds_card)
        ds_lay = QVBoxLayout(ds_card)
        ds_lay.setContentsMargins(14, 12, 14, 12)
        ds_lay.setSpacing(5)
        dh = QLabel("Dataset & Split Information")
        dh.setStyleSheet(f"font-size: 10.5pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        ds_lay.addWidget(dh)
        self.split_info_lbl = QLabel("Checking preprocessed split cache...")
        self.split_info_lbl.setWordWrap(True)
        self.split_info_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 8.8pt;")
        ds_lay.addWidget(self.split_info_lbl)
        ds_lay.addStretch()
        top_row.addWidget(ds_card, 2)

        # Hyperparameter Configuration Panel
        hp_card = QFrame()
        hp_card.setObjectName("Card")
        apply_panel_shadow(hp_card)
        hp_outer = QVBoxLayout(hp_card)
        hp_outer.setContentsMargins(14, 12, 14, 12)
        hp_outer.setSpacing(8)
        hh = QLabel("Hyperparameter Configuration (Defaults Shown)")
        hh.setStyleSheet(f"font-size: 10.5pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        hp_outer.addWidget(hh)

        grid = QGridLayout()
        grid.setSpacing(8)
        grid.addWidget(QLabel("Dataset Scope:"), 0, 0)
        self.scope_combo = QComboBox()
        self.scope_combo.addItems(["Combined (A + B)", "Training Set A", "Training Set B"])
        self.scope_combo.currentTextChanged.connect(self._refresh_dataset_split_info)
        grid.addWidget(self.scope_combo, 0, 1, 1, 3)

        grid.addWidget(QLabel("n_estimators (300):"), 1, 0)
        self.n_est_spin = QSpinBox()
        self.n_est_spin.setRange(10, 2000)
        self.n_est_spin.setSingleStep(50)
        self.n_est_spin.setValue(int(DEFAULT_XGBOOST_PARAMS["n_estimators"]))
        grid.addWidget(self.n_est_spin, 1, 1)

        grid.addWidget(QLabel("max_depth (5):"), 1, 2)
        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(2, 12)
        self.depth_spin.setValue(int(DEFAULT_XGBOOST_PARAMS["max_depth"]))
        grid.addWidget(self.depth_spin, 1, 3)

        grid.addWidget(QLabel("learning_rate (0.05):"), 2, 0)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setRange(0.005, 0.50)
        self.lr_spin.setDecimals(3)
        self.lr_spin.setSingleStep(0.01)
        self.lr_spin.setValue(float(DEFAULT_XGBOOST_PARAMS["learning_rate"]))
        grid.addWidget(self.lr_spin, 2, 1)

        grid.addWidget(QLabel("subsample (0.80):"), 2, 2)
        self.sub_spin = QDoubleSpinBox()
        self.sub_spin.setRange(0.3, 1.0)
        self.sub_spin.setSingleStep(0.05)
        self.sub_spin.setValue(float(DEFAULT_XGBOOST_PARAMS["subsample"]))
        grid.addWidget(self.sub_spin, 2, 3)

        grid.addWidget(QLabel("colsample (0.80):"), 3, 0)
        self.col_spin = QDoubleSpinBox()
        self.col_spin.setRange(0.3, 1.0)
        self.col_spin.setSingleStep(0.05)
        self.col_spin.setValue(float(DEFAULT_XGBOOST_PARAMS["colsample_bytree"]))
        grid.addWidget(self.col_spin, 3, 1)

        grid.addWidget(QLabel("early_stopping (30):"), 3, 2)
        self.es_spin = QSpinBox()
        self.es_spin.setRange(0, 200)
        self.es_spin.setValue(30)
        self.es_spin.setToolTip("Internal validation carved strictly from Training patients only; 30% Test set stays untouched.")
        grid.addWidget(self.es_spin, 3, 3)

        self.spw_cb = QCheckBox("Use training-only class imbalance weighting (scale_pos_weight = Neg / Pos)")
        self.spw_cb.setChecked(True)
        grid.addWidget(self.spw_cb, 4, 0, 1, 4)

        hp_outer.addLayout(grid)
        top_row.addWidget(hp_card, 3)
        root.addLayout(top_row)

        # Training Controls Bar
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_panel_shadow(ctrl)
        ctrl_layout = QHBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(14, 9, 14, 9)
        ctrl_layout.setSpacing(10)

        self.start_btn = QPushButton("Start Training")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.clicked.connect(self._on_start)
        ctrl_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop Training")
        self.stop_btn.setObjectName("DangerBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        ctrl_layout.addWidget(self.stop_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        ctrl_layout.addWidget(self.progress_bar, 1)

        self.status_pill = StatusPill("Ready", "neutral")
        ctrl_layout.addWidget(self.status_pill)
        root.addWidget(ctrl)

        # Output KPI Panels
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.card_train = MetricCard("Training Observations", "--", "Pos / Neg counts", THEME_COLORS["primary"], "database", THEME_COLORS["light_blue"])
        self.card_val = MetricCard("Internal ES Subset", "--", "Train-only (Test untouched)", THEME_COLORS["cyan"], "check", THEME_COLORS["light_cyan"])
        self.card_rounds = MetricCard("Boosted Rounds", "--", "Duration", THEME_COLORS["success"], "training", "#F0FDF4")
        self.card_loss = MetricCard("Internal Val LogLoss", "--", "scale_pos_weight", THEME_COLORS["warning"], "pulse", "#FFFBEB")
        for c in (self.card_train, self.card_val, self.card_rounds, self.card_loss):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Bottom Row: Loss Curve + Training Console / Event Log
        bot = QHBoxLayout()
        bot.setSpacing(12)
        self.loss_chart = ChartWidget((6.2, 3.5))

        log_card = QFrame()
        log_card.setObjectName("Card")
        apply_panel_shadow(log_card)
        log_lay = QVBoxLayout(log_card)
        log_lay.setContentsMargins(14, 12, 14, 12)
        log_lay.setSpacing(6)
        log_hdr = QLabel("Training Event Console & Saved Metadata")
        log_hdr.setStyleSheet(f"font-size: 10.2pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        log_lay.addWidget(log_hdr)

        self.console_box = QTextEdit()
        self.console_box.setReadOnly(True)
        self.console_box.setMinimumWidth(340)
        self.console_box.setStyleSheet(
            f"background-color: {THEME_COLORS['bg_card_alt']}; border: 1px solid {THEME_COLORS['border']}; "
            "font-family: Consolas, 'Courier New', monospace; font-size: 8.5pt;"
        )
        log_lay.addWidget(self.console_box)

        bot.addWidget(self.loss_chart, 3)
        bot.addWidget(log_card, 2)
        root.addLayout(bot, 1)

    def _append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.console_box.append(f"[{ts}] {msg}")

    def _refresh_dataset_split_info(self) -> None:
        if not PREPROCESSING_PIPELINE_PATH.is_file() or not PREPROCESSED_SPLITS_CACHE_PATH.is_file():
            self.split_info_lbl.setText(
                "No preprocessed split cache found.\nRun 70:30 Preprocessing (Page 4) before training."
            )
            return
        try:
            _, meta = load_preprocessing_pipeline()
            ss = meta.get("split_summary", {})
            sr = meta.get("split_ratios", {})
            scope = self.scope_combo.currentText() if hasattr(self, "scope_combo") else "Combined (A + B)"
            if scope in ("Training Set A", "Training Set B") and "by_source" in ss:
                src_blk = ss["by_source"].get(scope, {})
                tr = src_blk.get("train", {})
                te = src_blk.get("test", {})
            else:
                tr = ss.get("train", {})
                te = ss.get("test", {})
            ratio_txt = (
                f"{int(round(float(sr.get('train', 0.70)) * 100))}/{int(round(float(sr.get('test', 0.30)) * 100))}"
                if sr
                else "70/30"
            )
            self.split_info_lbl.setText(
                f"Active Scope: {scope} ({ratio_txt} split)\n"
                f"Train: {tr.get('patients', 0):,} pts | {tr.get('observations', 0):,} obs "
                f"({tr.get('sepsis_obs', 0):,} sepsis+ / {tr.get('non_sepsis_obs', tr.get('observations', 0) - tr.get('sepsis_obs', 0)):,} neg)\n"
                f"Held-Out Test: {te.get('patients', 0):,} pts | {te.get('observations', 0):,} obs\n"
                f"Features: {meta.get('feature_count', '--')} | Imputation: {meta.get('imputation_strategy', 'N/A')}"
            )
        except Exception:  # noqa: BLE001
            pass

    def _load_existing_model_info(self) -> None:
        ms = get_centralized_model_status()
        self.model_state_pill.set_state(ms["status"], ms["badge_kind"])
        self.model_state_pill.setToolTip(ms["detail"])
        if ms["verified"]:
            meta = ms["model_metadata"]
            self._populate_output(meta)
            self.status_pill.set_state(ms["status"], "success")
            self.ov_info_lbl.setText(
                f"Model Name: {meta.get('model_name', 'ESTra Phase-I Baseline')}\n"
                f"Algorithm: {meta.get('algorithm', 'XGBClassifier (hist)')}\n"
                f"Scope: {meta.get('dataset_scope', 'Combined (A + B)')} ({meta.get('split_ratio', '70/30')})\n"
                f"Last Trained: {meta.get('trained_at', 'N/A')}\n"
                f"Artifact: {XGBOOST_NATIVE_PATH.name} + {XGBOOST_MODEL_PATH.name}"
            )
            return
        self.status_pill.set_state(ms["status"], ms["badge_kind"])
        self.ov_info_lbl.setText(
            f"Model Name: ESTra Phase-I XGBoost Baseline\n"
            f"Algorithm: XGBClassifier (hist)\n"
            f"Status: {ms['status']}\n"
            f"Details: {ms['detail']}"
        )

    def _on_start(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        checks = get_system_status_checks()
        if not checks["preprocessing_verified"]:
            QMessageBox.warning(
                self,
                "Preprocessing Required",
                "Verified 70:30 preprocessed outputs were not found.\n"
                "Please run Data Preprocessing first.",
            )
            return

        scope = self.scope_combo.currentText()
        self._refresh_dataset_split_info()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.status_pill.set_state("Training Active...", "info")
        self.model_state_pill.set_state("Training...", "info")
        self._append_log(f"Starting XGBoost training on 70% Train split ({scope})...")

        self._worker = WorkerThread(
            train_xgboost_model,
            dataset_scope=scope,
            n_estimators=self.n_est_spin.value(),
            max_depth=self.depth_spin.value(),
            learning_rate=self.lr_spin.value(),
            subsample=self.sub_spin.value(),
            colsample_bytree=self.col_spin.value(),
            use_scale_pos_weight=self.spw_cb.isChecked(),
            early_stopping_rounds=self.es_spin.value(),
            pass_callbacks=True,
        )
        self._worker.progress_changed.connect(self._on_progress)
        self._worker.finished_result.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_stop(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            self.stop_btn.setEnabled(False)
            self.status_pill.set_state("Stopping...", "warning")
            self._append_log("Cooperative stop requested; finishing active boosting round...")

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_pill.set_state(f"{pct}%", "info")
        self._append_log(msg)
        self.status_message.emit(msg)

    def _on_finished(self, meta: Dict[str, Any]) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setValue(100)

        ms = get_centralized_model_status()
        if not ms["verified"]:
            self.status_pill.set_state(ms["status"], ms["badge_kind"])
            self.model_state_pill.set_state(ms["status"], ms["badge_kind"])
            QMessageBox.warning(self, "Verification Error", f"{ms['status']}:\n\n{ms['detail']}")
            return

        suffix = " (Stopped Early)" if meta.get("stopped_by_user") else ""
        self._populate_output(meta)
        self._load_existing_model_info()
        self._refresh_dataset_split_info()
        self.status_pill.set_state(f"Model Trained & Verified{suffix}", "success")
        self.model_state_pill.set_state(ms["status"], "success")
        self._append_log(
            f"{ms['status']} ({meta['num_boosted_rounds']} trees in {meta['training_duration_sec']}s). "
            f"Verified reload from {XGBOOST_NATIVE_PATH.name} and {XGBOOST_MODEL_PATH.name}."
        )
        self.training_completed.emit(meta)
        self.status_message.emit("Model verified from disk with preprocessing schema.")

    def _on_failed(self, err: str) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        first = err.strip().splitlines()[0]
        self.status_pill.set_state("Failed", "danger")
        self.model_state_pill.set_state("Training Failed", "danger")
        self._append_log(f"ERROR: {first} (full traceback in logs/estra_errors.log)")
        QMessageBox.warning(self, "Model Training Error", f"{first}\n\nDetails written to logs/estra_errors.log.")

    def _populate_output(self, meta: Dict[str, Any]) -> None:
        self.card_train.set_value(
            f"{meta.get('train_observations', 0):,}",
            f"{meta.get('train_patients', 0):,} pts ({meta.get('train_positive', 0):,} pos / {meta.get('train_negative', 0):,} neg)",
        )
        int_obs = int(meta.get("internal_val_observations", 0))
        self.card_val.set_value(
            f"{int_obs:,}" if int_obs > 0 else "Disabled",
            (
                f"{meta.get('internal_val_positive', 0):,} pos / {meta.get('internal_val_negative', 0):,} neg"
                if int_obs > 0
                else "early_stopping=0 (100% Train)"
            ),
        )
        self.card_rounds.set_value(
            f"{meta.get('num_boosted_rounds', '--')}",
            f"Duration: {meta.get('training_duration_sec', '--')}s",
        )
        val_hist = meta.get("eval_history", {}).get("val_logloss", [])
        tr_hist = meta.get("eval_history", {}).get("train_logloss", [])
        spw = meta.get("hyperparameters", {}).get("scale_pos_weight", 1.0)
        disp_loss = val_hist[-1] if val_hist else (tr_hist[-1] if tr_hist else None)
        self.card_loss.set_value(
            f"{disp_loss:.4f}" if disp_loss is not None else "--",
            f"scale_pos_weight={spw:.2f}",
        )

        ax = self.loss_chart.clear_and_get_axes()
        if tr_hist:
            rounds = range(1, len(tr_hist) + 1)
            ax.plot(rounds, tr_hist, color=THEME_COLORS["primary"], linewidth=2.0, label="Train Fit LogLoss")
            if val_hist:
                ax.plot(rounds, val_hist, color=THEME_COLORS["cyan"], linewidth=2.0, label="Internal-Val LogLoss")
            ax.set_xlabel("Boosting Round")
            ax.set_ylabel("LogLoss")
            ax.set_title("XGBoost Convergence (Training Split Only)")
            ChartWidget.style_legend(ax, loc="upper right")
        self.loss_chart.draw()

        if not self.console_box.toPlainText().strip():
            hp = meta.get("hyperparameters", {})
            self.console_box.setPlainText(
                f"Native Model: {XGBOOST_NATIVE_PATH}\n"
                f"Joblib Model: {XGBOOST_MODEL_PATH}\n"
                f"Metadata: {MODEL_METADATA_PATH}\n"
                f"Scope: {meta.get('dataset_scope', 'Combined (A + B)')} ({meta.get('split_ratio', '70/30')})\n"
                f"Trained At: {meta.get('trained_at')} | Features: {meta.get('feature_count')}\n"
                f"Params: n_estimators={hp.get('n_estimators')}, max_depth={hp.get('max_depth')}, "
                f"lr={hp.get('learning_rate')}, scale_pos_weight={hp.get('scale_pos_weight', 1.0):.2f}"
            )
