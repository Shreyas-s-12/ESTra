"""Main desktop window with left navigation rail, top command bar, and 7 pages."""

from __future__ import annotations

import json
from typing import Dict

from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from backend.dataset_manager import get_system_status_checks
from backend.xgboost_model import get_centralized_model_status
from config import (
    APP_TITLE,
    APP_VERSION,
    MODEL_METADATA_PATH,
    PREPROCESSING_PIPELINE_PATH,
    RESEARCH_DISCLAIMER,
    THEME_COLORS,
    XGBOOST_MODEL_PATH,
)
from ui.clinical_analysis import ClinicalAnalysisPage
from ui.dashboard import DashboardPage
from ui.dataset_viewer import DatasetViewerWidget
from ui.icons import get_icon
from ui.model_evaluation import ModelEvaluationPage
from ui.model_training import ModelTrainingPage
from ui.patient_prediction import PatientPredictionPage
from ui.preprocessing_view import PreprocessingPage
from ui.sidebar import SidebarWidget
from ui.theme.components import StatusPill


class MainWindow(QMainWindow):
    """Primary ESTra PyQt6 desktop workstation (Futuristic Clinical Intelligence UI)."""

    PAGE_TITLES: Dict[str, str] = {
        "overview": "Overview",
        "explorer": "Dataset Explorer",
        "clinical": "Clinical Analysis",
        "preprocessing": "Preprocessing",
        "training": "Model Training",
        "evaluation": "Model Evaluation",
        "prediction": "Patient Prediction",
    }

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1440, 900)
        self.setMinimumSize(1120, 700)

        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Left Navigation Rail
        self.sidebar = SidebarWidget(self)
        outer.addWidget(self.sidebar)

        # Right Workspace: Top Command Bar + Main Content Area
        right_wrap = QWidget(self)
        right_layout = QVBoxLayout(right_wrap)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        cmd_bar = QFrame()
        cmd_bar.setObjectName("HeaderBar")
        cmd_bar.setFixedHeight(58)
        h_layout = QHBoxLayout(cmd_bar)
        h_layout.setContentsMargins(20, 6, 20, 6)
        h_layout.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.breadcrumb_lbl = QLabel("ESTra  /  Clinical Intelligence  /  Overview")
        self.breadcrumb_lbl.setStyleSheet(
            f"font-size: 8pt; font-weight: 600; color: {THEME_COLORS['text_muted']};"
        )
        self.page_title_lbl = QLabel("Overview")
        self.page_title_lbl.setStyleSheet(
            f"font-size: 12.5pt; font-weight: 700; color: {THEME_COLORS['text_main']};"
        )
        title_col.addWidget(self.breadcrumb_lbl)
        title_col.addWidget(self.page_title_lbl)
        h_layout.addLayout(title_col)
        h_layout.addStretch()

        self.dataset_pill = StatusPill("Dataset: Checking...", "neutral")
        self.model_pill = StatusPill("Model: Checking...", "neutral")
        h_layout.addWidget(self.dataset_pill)
        h_layout.addWidget(self.model_pill)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("Refresh current page metrics and status")
        self.refresh_btn.clicked.connect(self._on_refresh_current)
        h_layout.addWidget(self.refresh_btn)

        self.info_btn = QPushButton()
        self.info_btn.setToolTip("Workspace Settings & Research Disclaimer")
        self.info_btn.setIcon(get_icon("settings", color=THEME_COLORS["text_secondary"], size=16))
        self.info_btn.setIconSize(QSize(16, 16))
        self.info_btn.setFixedSize(34, 34)
        self.info_btn.clicked.connect(self._show_workspace_info)
        h_layout.addWidget(self.info_btn)

        right_layout.addWidget(cmd_bar)

        self.stack = QStackedWidget()
        right_layout.addWidget(self.stack, 1)
        outer.addWidget(right_wrap, 1)

        # Status Bar
        self.status_bar = QStatusBar(self)
        self.status_bar.showMessage("ESTra Clinical Intelligence Platform ready.")
        self.setStatusBar(self.status_bar)

        # Instantiate all 7 pages once
        self.pages: Dict[str, QWidget] = {
            "overview": DashboardPage(self),
            "explorer": DatasetViewerWidget(self),
            "clinical": ClinicalAnalysisPage(self),
            "preprocessing": PreprocessingPage(self),
            "training": ModelTrainingPage(self),
            "evaluation": ModelEvaluationPage(self),
            "prediction": PatientPredictionPage(self),
        }

        for page in self.pages.values():
            self.stack.addWidget(page)
            if hasattr(page, "status_message"):
                page.status_message.connect(self.status_bar.showMessage)

        self.pages["overview"].dataset_status_updated.connect(self._on_dataset_status)
        self.pages["preprocessing"].preprocessing_completed.connect(self._on_pipeline_updated)
        self.pages["preprocessing"].open_processed_in_explorer.connect(self._on_open_processed_explorer)
        self.pages["training"].training_completed.connect(self._on_model_updated)
        self.sidebar.page_selected.connect(self._switch_page)
        self.sidebar.settings_clicked.connect(self._show_workspace_info)

        self._refresh_model_pill()
        self._switch_page("overview")

    def _refresh_model_pill(self) -> None:
        ms = get_centralized_model_status()
        self.model_pill.set_state(ms["header_text"], ms["badge_kind"])
        self.model_pill.setToolTip(ms["detail"])

    def _on_pipeline_updated(self, _meta: dict) -> None:
        self.pages["training"]._refresh_dataset_split_info()
        self.pages["evaluation"].refresh_status()
        self.pages["prediction"].refresh_readiness()
        self.pages["explorer"].refresh_patient_index()
        self.pages["overview"].load_dashboard()

    def _on_open_processed_explorer(self) -> None:
        self.sidebar.select_page("explorer")
        self.pages["explorer"].open_preprocessed_view()

    def _on_model_updated(self, _meta: dict) -> None:
        self._refresh_model_pill()
        self.pages["evaluation"].refresh_status()
        self.pages["prediction"].refresh_readiness()
        self.pages["overview"].load_dashboard()

    def _on_dataset_status(self, available: bool, sidebar_text: str) -> None:
        self.sidebar.set_dataset_status(available, sidebar_text)
        if available:
            self.dataset_pill.set_state("Dataset: Connected", "success")
        else:
            self.dataset_pill.set_state("Dataset: Unavailable", "danger")

    def _on_refresh_current(self) -> None:
        self._refresh_model_pill()
        cur = self.stack.currentWidget()
        if cur is self.pages["overview"]:
            self.pages["overview"].load_dashboard()
        elif cur is self.pages["explorer"]:
            self.pages["explorer"].refresh_patient_index()
        elif cur is self.pages["clinical"]:
            self.pages["clinical"].load_initial_analysis()
        elif cur is self.pages["training"]:
            self.pages["training"]._refresh_dataset_split_info()
            self.pages["training"]._load_existing_model_info()
        elif cur is self.pages["evaluation"] and self.pages["evaluation"]._eval_result is not None:
            self.pages["evaluation"].run_evaluation()
        self.status_bar.showMessage("Refreshed workspace state.")

    def _switch_page(self, key: str) -> None:
        widget = self.pages.get(key)
        if widget is None:
            return
        self.stack.setCurrentWidget(widget)
        title = self.PAGE_TITLES.get(key, "ESTra")
        self.page_title_lbl.setText(title)
        self.breadcrumb_lbl.setText(f"ESTra  /  Clinical Intelligence  /  {title}")

    def _show_workspace_info(self) -> None:
        checks = get_system_status_checks()
        st = checks["dataset_status"]
        ms = checks["model_status_info"]
        prep_ok = "Verified (70:30)" if checks["preprocessing_verified"] else "Not generated / Unverified"
        eval_ok = "Completed" if checks["evaluation_completed"] else "Not run"
        QMessageBox.information(
            self,
            f"ESTra {APP_VERSION} — Workspace & Settings",
            f"Training Set A CSVs: {st['set_a_csv_count']:,}\n"
            f"Training Set B CSVs: {st['set_b_csv_count']:,}\n"
            f"Preprocessing Status: {prep_ok}\n"
            f"XGBoost Model Status: {ms['status']}\n"
            f"Details: {ms['detail']}\n"
            f"Test Evaluation: {eval_ok}\n\n"
            f"{RESEARCH_DISCLAIMER}",
        )
