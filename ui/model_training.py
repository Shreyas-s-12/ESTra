"""XGBoost Model Training page in Premium Light Theme."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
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

from backend.preprocessing import load_preprocessing_pipeline
from backend.utils import WorkerThread
from backend.xgboost_model import load_saved_xgboost_model, train_xgboost_model
from config import (
    DEFAULT_XGBOOST_PARAMS,
    MODEL_METADATA_PATH,
    PREPROCESSING_PIPELINE_PATH,
    THEME_COLORS,
    XGBOOST_MODEL_PATH,
)
from ui.components.chart_widget import ChartWidget
from ui.components.metric_card import MetricCard
from ui.styles import apply_card_shadow


class ModelTrainingPage(QWidget):
    """Train, monitor, stop, and inspect the Phase-I XGBoost early sepsis model."""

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
        root.setContentsMargins(24, 18, 24, 24)
        root.setSpacing(14)

        title = QLabel("XGBoost Model Training")
        title.setStyleSheet(f"font-size: 19pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        sub = QLabel(
            "Train the Phase-I XGBoost baseline classifier on the patient-level training split, "
            "monitor LogLoss on validation, and leave the test split untouched."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9.5pt;")
        root.addWidget(title)
        root.addWidget(sub)

        # Top Row: XGBoost Model Info + Dataset Split Info | Hyperparameter Configuration
        top_row = QHBoxLayout()
        top_row.setSpacing(14)

        info_card = QFrame()
        info_card.setObjectName("Card")
        apply_card_shadow(info_card)
        info_lay = QVBoxLayout(info_card)
        info_lay.setContentsMargins(16, 14, 16, 14)
        info_lay.setSpacing(6)
        ih = QLabel("Model & Dataset Split Information")
        ih.setStyleSheet(f"font-size: 11pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        info_lay.addWidget(ih)
        self.split_info_lbl = QLabel("Checking preprocessed splits...")
        self.split_info_lbl.setWordWrap(True)
        self.split_info_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9pt; line-height: 1.4;")
        info_lay.addWidget(self.split_info_lbl)
        info_lay.addStretch()
        top_row.addWidget(info_card, 2)

        hp_card = QFrame()
        hp_card.setObjectName("Card")
        apply_card_shadow(hp_card)
        hp_outer = QVBoxLayout(hp_card)
        hp_outer.setContentsMargins(16, 14, 16, 14)
        hp_outer.setSpacing(10)
        hh = QLabel("Hyperparameter Configuration")
        hh.setStyleSheet(f"font-size: 11pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        hp_outer.addWidget(hh)

        grid = QGridLayout()
        grid.setSpacing(10)
        grid.addWidget(QLabel("n_estimators:"), 0, 0)
        self.n_est_spin = QSpinBox()
        self.n_est_spin.setRange(10, 2000)
        self.n_est_spin.setSingleStep(50)
        self.n_est_spin.setValue(int(DEFAULT_XGBOOST_PARAMS["n_estimators"]))
        grid.addWidget(self.n_est_spin, 0, 1)

        grid.addWidget(QLabel("max_depth:"), 0, 2)
        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(2, 12)
        self.depth_spin.setValue(int(DEFAULT_XGBOOST_PARAMS["max_depth"]))
        grid.addWidget(self.depth_spin, 0, 3)

        grid.addWidget(QLabel("learning_rate:"), 0, 4)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setRange(0.005, 0.50)
        self.lr_spin.setDecimals(3)
        self.lr_spin.setSingleStep(0.01)
        self.lr_spin.setValue(float(DEFAULT_XGBOOST_PARAMS["learning_rate"]))
        grid.addWidget(self.lr_spin, 0, 5)

        grid.addWidget(QLabel("subsample:"), 1, 0)
        self.sub_spin = QDoubleSpinBox()
        self.sub_spin.setRange(0.3, 1.0)
        self.sub_spin.setSingleStep(0.05)
        self.sub_spin.setValue(float(DEFAULT_XGBOOST_PARAMS["subsample"]))
        grid.addWidget(self.sub_spin, 1, 1)

        grid.addWidget(QLabel("colsample_bytree:"), 1, 2)
        self.col_spin = QDoubleSpinBox()
        self.col_spin.setRange(0.3, 1.0)
        self.col_spin.setSingleStep(0.05)
        self.col_spin.setValue(float(DEFAULT_XGBOOST_PARAMS["colsample_bytree"]))
        grid.addWidget(self.col_spin, 1, 3)

        grid.addWidget(QLabel("early_stopping:"), 1, 4)
        self.es_spin = QSpinBox()
        self.es_spin.setRange(0, 200)
        self.es_spin.setValue(30)
        grid.addWidget(self.es_spin, 1, 5)

        self.spw_cb = QCheckBox("Apply training-only imbalance weighting (scale_pos_weight = Neg / Pos)")
        self.spw_cb.setChecked(True)
        grid.addWidget(self.spw_cb, 2, 0, 1, 6)

        hp_outer.addLayout(grid)
        top_row.addWidget(hp_card, 3)
        root.addLayout(top_row)

        # Controls Bar Card
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_card_shadow(ctrl)
        ctrl_layout = QHBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(14, 10, 14, 10)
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

        self.status_lbl = QLabel("Ready")
        self.status_lbl.setMinimumWidth(240)
        self.status_lbl.setStyleSheet(
            f"background-color: {THEME_COLORS['light_blue']}; color: {THEME_COLORS['primary']}; "
            "border: 1px solid #DBEAFE; border-radius: 10px; padding: 4px 10px; font-weight: 600;"
        )
        ctrl_layout.addWidget(self.status_lbl)
        root.addWidget(ctrl)

        # Output Metric Cards
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.card_train = MetricCard("Training Observations", "--", "Pos / Neg counts", THEME_COLORS["primary"], "database", THEME_COLORS["light_blue"])
        self.card_val = MetricCard("Validation Observations", "--", "Pos / Neg counts", THEME_COLORS["secondary"], "check", THEME_COLORS["light_blue"])
        self.card_rounds = MetricCard("Boosted Rounds", "--", "Duration", THEME_COLORS["success"], "training", "#F0FDF4")
        self.card_loss = MetricCard("Final Val LogLoss", "--", "scale_pos_weight", THEME_COLORS["warning"], "pulse", "#FFFBEB")
        for c in (self.card_train, self.card_val, self.card_rounds, self.card_loss):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Bottom Row: Loss Curve + Saved Model Configuration Card
        bot = QHBoxLayout()
        bot.setSpacing(14)
        self.loss_chart = ChartWidget((6.2, 3.6))

        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        apply_card_shadow(cfg_card)
        cfg_lay = QVBoxLayout(cfg_card)
        cfg_lay.setContentsMargins(14, 12, 14, 12)
        cfg_lbl = QLabel("Saved Model Configuration & Metadata")
        cfg_lbl.setStyleSheet(f"font-size: 10.5pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        cfg_lay.addWidget(cfg_lbl)

        self.meta_box = QTextEdit()
        self.meta_box.setReadOnly(True)
        self.meta_box.setMinimumWidth(340)
        cfg_lay.addWidget(self.meta_box)

        bot.addWidget(self.loss_chart, 3)
        bot.addWidget(cfg_card, 2)
        root.addLayout(bot, 1)

    def _refresh_dataset_split_info(self) -> None:
        if not PREPROCESSING_PIPELINE_PATH.is_file():
            self.split_info_lbl.setText(
                "No preprocessed split cache found yet. Run Step 4 (Preprocessing) before training.\n\n"
                f"Target Artifact: {XGBOOST_MODEL_PATH}"
            )
            return
        try:
            _, meta = load_preprocessing_pipeline()
            ss = meta.get("split_summary", {})
            tr = ss.get("train", {})
            va = ss.get("val", {})
            self.split_info_lbl.setText(
                f"Algorithm: XGBClassifier (tree_method=hist)\n"
                f"Dataset Scope: {meta.get('dataset_scope', 'N/A')}\n"
                f"Train Split: {tr.get('patients', 0):,} patients / {tr.get('observations', 0):,} rows\n"
                f"Val Split: {va.get('patients', 0):,} patients / {va.get('observations', 0):,} rows\n"
                f"Imputation: {meta.get('imputation_strategy', 'N/A')}\n"
                f"Model Save Path: {XGBOOST_MODEL_PATH}"
            )
        except Exception:  # noqa: BLE001
            pass

    def _load_existing_model_info(self) -> None:
        if XGBOOST_MODEL_PATH.is_file():
            try:
                _, meta = load_saved_xgboost_model()
                self._populate_output(meta)
                self.status_lbl.setText("Saved model ready")
            except Exception:  # noqa: BLE001
                pass

    def _on_start(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        self._refresh_dataset_split_info()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Initializing XGBoost...")

        self._worker = WorkerThread(
            train_xgboost_model,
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
            self.status_lbl.setText("Stopping after current tree...")

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_lbl.setText(msg)
        self.status_message.emit(msg)

    def _on_finished(self, meta: Dict[str, Any]) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        suffix = " (stopped early)" if meta.get("stopped_by_user") else ""
        self.status_lbl.setText(f"Trained {meta['num_boosted_rounds']} rounds{suffix}")
        self._populate_output(meta)
        self._refresh_dataset_split_info()
        self.training_completed.emit(meta)
        self.status_message.emit("XGBoost model trained and saved via Joblib.")

    def _on_failed(self, err: str) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        first = err.strip().splitlines()[0]
        self.status_lbl.setText(f"Error: {first}")
        QMessageBox.warning(self, "Model Training Error", first)

    def _populate_output(self, meta: Dict[str, Any]) -> None:
        self.card_train.set_value(
            f"{meta.get('train_observations', 0):,}",
            f"{meta.get('train_positive', 0):,} pos / {meta.get('train_negative', 0):,} neg",
        )
        self.card_val.set_value(
            f"{meta.get('val_observations', 0):,}",
            f"{meta.get('val_positive', 0):,} pos / {meta.get('val_negative', 0):,} neg",
        )
        self.card_rounds.set_value(
            f"{meta.get('num_boosted_rounds', '--')}",
            f"Time: {meta.get('training_duration_sec', '--')}s",
        )
        val_hist = meta.get("eval_history", {}).get("val_logloss", [])
        tr_hist = meta.get("eval_history", {}).get("train_logloss", [])
        spw = meta.get("hyperparameters", {}).get("scale_pos_weight", 1.0)
        self.card_loss.set_value(
            f"{val_hist[-1]:.4f}" if val_hist else "--",
            f"scale_pos_weight={spw:.2f}",
        )

        ax = self.loss_chart.clear_and_get_axes()
        if tr_hist and val_hist:
            rounds = range(1, len(tr_hist) + 1)
            ax.plot(rounds, tr_hist, color=THEME_COLORS["primary"], linewidth=2.0, label="Train LogLoss")
            ax.plot(rounds, val_hist, color=THEME_COLORS["warning"], linewidth=2.0, label="Validation LogLoss")
            ax.set_xlabel("Boosting Round")
            ax.set_ylabel("LogLoss")
            ax.set_title("XGBoost Training vs. Validation LogLoss")
            ChartWidget.style_legend(ax, loc="upper right")
        self.loss_chart.draw()

        hp = meta.get("hyperparameters", {})
        prep = meta.get("preprocessing_config", {})
        self.meta_box.setPlainText(
            f"Model Version: {meta.get('model_version')}\n"
            f"Trained At: {meta.get('trained_at')}\n"
            f"Saved Model: {XGBOOST_MODEL_PATH}\n"
            f"Saved Metadata: {MODEL_METADATA_PATH}\n"
            f"Features: {meta.get('feature_count')}\n\n"
            f"Hyperparameters:\n"
            f"  n_estimators={hp.get('n_estimators')}, max_depth={hp.get('max_depth')}, "
            f"lr={hp.get('learning_rate')}, subsample={hp.get('subsample')}, colsample={hp.get('colsample_bytree')}\n"
            f"  scale_pos_weight={hp.get('scale_pos_weight', 1.0):.3f}\n\n"
            f"Preprocessing:\n"
            f"  scope={prep.get('dataset_scope')}\n"
            f"  imputation={prep.get('imputation_strategy')}\n"
            f"  scaling={prep.get('scaling_strategy')}\n"
            f"  missing_indicators={prep.get('include_missing_indicators')}"
        )
