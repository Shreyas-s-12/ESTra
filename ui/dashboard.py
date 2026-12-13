"""Overview Dashboard page displaying live dataset KPIs and analytical charts."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from backend.clinical_analysis import get_variable_distribution
from backend.dataset_manager import get_dashboard_overview
from backend.utils import WorkerThread
from config import APP_NAME, APP_SUBTITLE, THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.metric_card import MetricCard


class DashboardPage(QWidget):
    """Default landing dashboard with live dataset metrics and 5 real-data charts."""

    status_message = pyqtSignal(str)
    dataset_status_updated = pyqtSignal(bool, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[WorkerThread] = None
        self._build_ui()
        self.load_dashboard()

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
        root.setContentsMargins(18, 16, 18, 18)
        root.setSpacing(14)

        # Header Card
        hdr_card = QFrame()
        hdr_card.setObjectName("Card")
        hdr_layout = QHBoxLayout(hdr_card)
        hdr_layout.setContentsMargins(16, 14, 16, 14)

        title_col = QVBoxLayout()
        h1 = QLabel(f"{APP_NAME} — Early Sepsis Detection Using Clinical Time-Series Data")
        h1.setStyleSheet(f"font-size: 16pt; font-weight: 800; color: {THEME_COLORS['text_main']}; background: transparent;")
        h2 = QLabel(APP_SUBTITLE)
        h2.setStyleSheet(f"font-size: 9.5pt; color: {THEME_COLORS['secondary']}; background: transparent;")
        title_col.addWidget(h1)
        title_col.addWidget(h2)
        hdr_layout.addLayout(title_col)
        hdr_layout.addStretch()

        self.status_badge = QLabel("Checking Dataset...")
        self.status_badge.setStyleSheet(
            f"background-color: #0F172A; border: 1px solid {THEME_COLORS['border']}; "
            "border-radius: 14px; padding: 6px 12px; font-weight: 600;"
        )
        hdr_layout.addWidget(self.status_badge)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("PrimaryBtn")
        self.refresh_btn.clicked.connect(self.load_dashboard)
        hdr_layout.addWidget(self.refresh_btn)
        root.addWidget(hdr_card)

        # 6 Metric Cards
        grid = QGridLayout()
        grid.setSpacing(10)
        self.card_total = MetricCard("Total Patients", "--", "Combined Cohort", THEME_COLORS["primary"])
        self.card_set_a = MetricCard("Training Set A Patients", "--", "Hospital System A", THEME_COLORS["secondary"])
        self.card_set_b = MetricCard("Training Set B Patients", "--", "Hospital System B", "#60A5FA")
        self.card_vars = MetricCard("Total Clinical Variables", "--", "Excl. SepsisLabel target", "#A78BFA")
        self.card_sep = MetricCard("Sepsis-Positive Patients", "--", "Prevalence %", THEME_COLORS["danger"])
        self.card_non = MetricCard("Non-Sepsis Patients", "--", "Control ICU cohort", THEME_COLORS["success"])

        cards = [
            self.card_total, self.card_set_a, self.card_set_b,
            self.card_vars, self.card_sep, self.card_non,
        ]
        for idx, card in enumerate(cards):
            grid.addWidget(card, idx // 3, idx % 3)
        root.addLayout(grid)

        # Charts Grid (5 charts)
        charts_grid = QGridLayout()
        charts_grid.setSpacing(12)
        self.chart_sepsis = ChartWidget((5.4, 3.3))
        self.chart_splits = ChartWidget((5.4, 3.3))
        self.chart_missing = ChartWidget((5.4, 3.6))
        self.chart_var_dist = ChartWidget((5.4, 3.6))
        self.chart_obs_stats = ChartWidget((11.0, 3.2))

        charts_grid.addWidget(self.chart_sepsis, 0, 0)
        charts_grid.addWidget(self.chart_splits, 0, 1)
        charts_grid.addWidget(self.chart_missing, 1, 0)
        charts_grid.addWidget(self.chart_var_dist, 1, 1)
        charts_grid.addWidget(self.chart_obs_stats, 2, 0, 1, 2)
        root.addLayout(charts_grid)

    def load_dashboard(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.refresh_btn.setEnabled(False)
        self.status_message.emit("Loading dataset overview metrics...")

        def _fetch() -> Dict[str, Any]:
            ov = get_dashboard_overview()
            if ov.get("available"):
                ov["hr_dist"] = get_variable_distribution("HR")
            return ov

        self._worker = WorkerThread(_fetch)
        self._worker.finished_result.connect(self._on_loaded)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_loaded(self, ov: Dict[str, Any]) -> None:
        self.refresh_btn.setEnabled(True)
        if not ov.get("available"):
            self._set_unavailable("No processed CSV or raw PSV files found under dataset/.")
            return

        tot = ov["total_patients"]
        a_cnt = ov["set_a_patients"]
        b_cnt = ov["set_b_patients"]
        sep_cnt = ov["sepsis_positive_patients"]
        non_cnt = ov["non_sepsis_patients"]

        self.card_total.set_value(f"{tot:,}", f"{ov['total_observations']:,} total ICU hours")
        self.card_set_a.set_value(f"{a_cnt:,}", f"{ov['set_a_sepsis_patients']:,} sepsis-positive")
        self.card_set_b.set_value(f"{b_cnt:,}", f"{ov['set_b_sepsis_patients']:,} sepsis-positive")
        self.card_vars.set_value(f"{ov['total_clinical_variables']}", "8 Vitals + 26 Labs + 6 Demo/ICU")
        self.card_sep.set_value(f"{sep_cnt:,}", f"{ov['sepsis_positive_pct']:.2f}% of patients")
        self.card_non.set_value(f"{non_cnt:,}", f"{100.0 - ov['sepsis_positive_pct']:.2f}% of patients")

        badge_txt = f"Dataset Ready • {tot:,} CSV Patients"
        self.status_badge.setText(badge_txt)
        self.status_badge.setStyleSheet(
            f"background-color: #064E3B; color: #A7F3D0; border: 1px solid {THEME_COLORS['success']}; "
            "border-radius: 14px; padding: 6px 12px; font-weight: 700;"
        )
        self.dataset_status_updated.emit(True, f"Available\nSet A: {a_cnt:,} | Set B: {b_cnt:,}")
        self._render_charts(ov)
        self.status_message.emit(f"Dashboard updated ({tot:,} patients, {ov['total_observations']:,} observations).")

    def _on_failed(self, err: str) -> None:
        self.refresh_btn.setEnabled(True)
        self._set_unavailable(err.strip().splitlines()[0])

    def _set_unavailable(self, reason: str) -> None:
        self.status_badge.setText("Dataset Unavailable")
        self.status_badge.setStyleSheet(
            f"background-color: #7F1D1D; color: #FECACA; border: 1px solid {THEME_COLORS['danger']}; "
            "border-radius: 14px; padding: 6px 12px; font-weight: 700;"
        )
        self.dataset_status_updated.emit(False, f"Unavailable:\n{reason}")
        self.status_message.emit(f"Dataset error: {reason}")

    def _render_charts(self, ov: Dict[str, Any]) -> None:
        # 1. Sepsis vs Non-Sepsis Distribution
        ax1 = self.chart_sepsis.clear_and_get_axes()
        cats = ["Non-Sepsis\nPatients", "Sepsis-Positive\nPatients"]
        vals = [ov["non_sepsis_patients"], ov["sepsis_positive_patients"]]
        bars = ax1.bar(cats, vals, color=[THEME_COLORS["success"], THEME_COLORS["danger"]], width=0.5)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom",
                     color=THEME_COLORS["text_main"], fontsize=9, fontweight="bold")
        ax1.set_title("Sepsis vs. Non-Sepsis Patient Distribution")
        ax1.set_ylabel("Patients")
        ax1.set_ylim(0, max(vals) * 1.15)
        self.chart_sepsis.draw()

        # 2. Training Set A vs Training Set B Distribution
        ax2 = self.chart_splits.clear_and_get_axes()
        x = np.arange(2)
        non_s = [ov["set_a_non_sepsis_patients"], ov["set_b_non_sepsis_patients"]]
        sep_s = [ov["set_a_sepsis_patients"], ov["set_b_sepsis_patients"]]
        ax2.bar(x, non_s, width=0.45, label="Non-Sepsis", color=THEME_COLORS["primary"])
        ax2.bar(x, sep_s, width=0.45, bottom=non_s, label="Sepsis-Positive", color=THEME_COLORS["danger"])
        ax2.set_xticks(x)
        ax2.set_xticklabels(["Training Set A", "Training Set B"])
        ax2.set_title("Training Set A vs. Training Set B Cohort Split")
        ax2.set_ylabel("Patients")
        ax2.legend(facecolor="#111C2E", edgecolor=THEME_COLORS["border"], labelcolor=THEME_COLORS["text_main"], fontsize=8.5)
        self.chart_splits.draw()

        # 3. Missing-Value Overview (Top 12 variables by missingness)
        ax3 = self.chart_missing.clear_and_get_axes()
        clin_df = ov.get("clinical_summary_df")
        if clin_df is not None and not clin_df.empty:
            top_miss = clin_df.sort_values("missing_pct", ascending=False).head(12).iloc[::-1]
            ax3.barh(top_miss["variable"], top_miss["missing_pct"], color=THEME_COLORS["warning"])
            ax3.set_xlim(0, 105)
            ax3.set_title("Missing-Value Overview (Top 12 Highest Missingness)")
            ax3.set_xlabel("Missing Observations (%)")
        else:
            ax3.text(0.5, 0.5, "Clinical summary not found", ha="center", va="center", color=THEME_COLORS["text_secondary"])
        self.chart_missing.draw()

        # 4. Clinical Variable Distribution (Heart Rate from real stratified cohort)
        ax4 = self.chart_var_dist.clear_and_get_axes()
        hr = ov.get("hr_dist")
        if hr and hr["sepsis_count"] > 0:
            s_vals = hr["sepsis_values"]
            n_vals = hr["non_sepsis_values"]
            lo, hi = np.percentile(np.concatenate([s_vals, n_vals]), [1, 99])
            s_c = s_vals[(s_vals >= lo) & (s_vals <= hi)]
            n_c = n_vals[(n_vals >= lo) & (n_vals <= hi)]
            ax4.hist(n_c, bins=30, density=True, alpha=0.55, color=THEME_COLORS["secondary"], label="SepsisLabel=0")
            ax4.hist(s_c, bins=30, density=True, alpha=0.55, color=THEME_COLORS["danger"], label="SepsisLabel=1")
            ax4.set_title("Heart Rate (HR) Distribution by SepsisLabel (Cohort Sample)")
            ax4.set_xlabel("HR (beats/min)")
            ax4.set_ylabel("Density")
            ax4.legend(facecolor="#111C2E", edgecolor=THEME_COLORS["border"], labelcolor=THEME_COLORS["text_main"], fontsize=8.5)
        self.chart_var_dist.draw()

        # 5. Patient Observation Statistics (ICU Length of Stay Distribution)
        ax5 = self.chart_obs_stats.clear_and_get_axes()
        obs = ov["obs_per_patient"]
        clipped = obs[obs <= 120]
        ax5.hist(clipped, bins=40, color=THEME_COLORS["primary"], edgecolor="#0B1220", alpha=0.85)
        ax5.axvline(ov["mean_obs"], color=THEME_COLORS["warning"], linestyle="--", linewidth=1.6, label=f"Mean: {ov['mean_obs']:.1f}h")
        ax5.axvline(ov["median_obs"], color=THEME_COLORS["secondary"], linestyle="-.", linewidth=1.6, label=f"Median: {ov['median_obs']:.1f}h")
        ax5.set_title(
            f"Patient ICU Observation Length Distribution (Min={ov['min_obs']}h, Max={ov['max_obs']}h; clipped <=120h for display)"
        )
        ax5.set_xlabel("Hourly Observations per Patient")
        ax5.set_ylabel("Patient Count")
        ax5.legend(facecolor="#111C2E", edgecolor=THEME_COLORS["border"], labelcolor=THEME_COLORS["text_main"], fontsize=8.5)
        self.chart_obs_stats.draw()
