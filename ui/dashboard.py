"""Clinical Intelligence Dashboard (Overview) page in Premium Light Theme."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from PyQt6.QtCore import pyqtSignal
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
from config import THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.metric_card import MetricCard
from ui.styles import apply_card_shadow


class DashboardPage(QWidget):
    """Default Clinical Intelligence Dashboard with 6 KPI cards and real-data charts."""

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
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(18)

        # Page Hero Header
        hdr_row = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        h1 = QLabel("Clinical Intelligence Dashboard")
        h1.setStyleSheet(
            f"font-size: 19pt; font-weight: 700; color: {THEME_COLORS['text_main']}; background: transparent;"
        )
        h2 = QLabel("Monitor dataset characteristics, clinical observations and machine learning performance.")
        h2.setStyleSheet(
            f"font-size: 10pt; color: {THEME_COLORS['text_secondary']}; background: transparent;"
        )
        title_col.addWidget(h1)
        title_col.addWidget(h2)
        hdr_row.addLayout(title_col)
        hdr_row.addStretch()

        self.status_badge = QLabel("Checking Dataset...")
        self.status_badge.setStyleSheet(
            f"background-color: {THEME_COLORS['light_blue']}; color: {THEME_COLORS['primary']}; "
            "border: 1px solid #DBEAFE; border-radius: 14px; padding: 6px 14px; font-weight: 600;"
        )
        hdr_row.addWidget(self.status_badge)

        self.refresh_btn = QPushButton("Refresh Metrics")
        self.refresh_btn.setObjectName("PrimaryBtn")
        self.refresh_btn.clicked.connect(self.load_dashboard)
        hdr_row.addWidget(self.refresh_btn)
        root.addLayout(hdr_row)

        # 6 Metric Cards (3x2 grid)
        grid = QGridLayout()
        grid.setSpacing(14)
        self.card_total = MetricCard(
            "Total Patients", "--", "Combined Cohort",
            accent_color=THEME_COLORS["primary"], icon_name="users", icon_bg=THEME_COLORS["light_blue"],
        )
        self.card_set_a = MetricCard(
            "Training Set A", "--", "Hospital System A",
            accent_color=THEME_COLORS["primary"], icon_name="database", icon_bg=THEME_COLORS["light_blue"],
        )
        self.card_set_b = MetricCard(
            "Training Set B", "--", "Hospital System B",
            accent_color=THEME_COLORS["secondary"], icon_name="database", icon_bg=THEME_COLORS["light_blue"],
        )
        self.card_vars = MetricCard(
            "Clinical Variables", "--", "Excl. SepsisLabel target",
            accent_color=THEME_COLORS["primary"], icon_name="pulse", icon_bg=THEME_COLORS["light_blue"],
        )
        self.card_sep_obs = MetricCard(
            "Sepsis-Positive Observations", "--", "SepsisLabel = 1 rows",
            accent_color=THEME_COLORS["danger"], icon_name="alert", icon_bg="#FEF2F2",
        )
        self.card_non_obs = MetricCard(
            "Non-Sepsis Observations", "--", "SepsisLabel = 0 rows",
            accent_color=THEME_COLORS["success"], icon_name="check", icon_bg="#F0FDF4",
        )

        cards = [
            self.card_total, self.card_set_a, self.card_set_b,
            self.card_vars, self.card_sep_obs, self.card_non_obs,
        ]
        for idx, card in enumerate(cards):
            grid.addWidget(card, idx // 3, idx % 3)
        root.addLayout(grid)

        # Row 1 Charts (2 columns): Sepsis vs Non-Sepsis | Training Set A vs B
        row1 = QHBoxLayout()
        row1.setSpacing(14)
        self.chart_sepsis = ChartWidget((5.6, 3.4))
        self.chart_splits = ChartWidget((5.6, 3.4))
        row1.addWidget(self.chart_sepsis, 1)
        row1.addWidget(self.chart_splits, 1)
        root.addLayout(row1)

        # Row 2 Charts (2 columns): Missing-Value Overview | Clinical Variable Statistics
        row2 = QHBoxLayout()
        row2.setSpacing(14)
        self.chart_missing = ChartWidget((5.6, 3.7))
        self.chart_var_dist = ChartWidget((5.6, 3.7))
        row2.addWidget(self.chart_missing, 1)
        row2.addWidget(self.chart_var_dist, 1)
        root.addLayout(row2)

        # Row 3: Patient Observation Statistics + Dataset Information Card
        row3 = QHBoxLayout()
        row3.setSpacing(14)
        self.chart_obs_stats = ChartWidget((7.2, 3.2))
        row3.addWidget(self.chart_obs_stats, 3)

        self.info_card = QFrame()
        self.info_card.setObjectName("Card")
        apply_card_shadow(self.info_card)
        info_layout = QVBoxLayout(self.info_card)
        info_layout.setContentsMargins(18, 16, 18, 16)
        info_layout.setSpacing(8)

        info_title = QLabel("Dataset Information")
        info_title.setStyleSheet(
            f"font-size: 11.5pt; font-weight: 700; color: {THEME_COLORS['text_main']}; background: transparent;"
        )
        info_layout.addWidget(info_title)

        self.info_rows_layout = QVBoxLayout()
        self.info_rows_layout.setSpacing(6)
        info_layout.addLayout(self.info_rows_layout)
        info_layout.addStretch()
        row3.addWidget(self.info_card, 2)
        root.addLayout(row3)

    def _populate_info_card(self, ov: Dict[str, Any]) -> None:
        while self.info_rows_layout.count():
            item = self.info_rows_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                while item.layout().count():
                    sub = item.layout().takeAt(0)
                    if sub.widget():
                        sub.widget().deleteLater()

        tot_obs = ov["total_observations"]
        sep_p = ov["sepsis_positive_patients"]
        tot_p = ov["total_patients"]
        entries = [
            ("Source Cohort", "PhysioNet / CinC Challenge 2019"),
            ("Primary Format", "Individual Patient CSVs (Processed)"),
            ("Total Hourly Rows", f"{tot_obs:,}"),
            ("Sepsis Patients", f"{sep_p:,} ({100.0 * sep_p / tot_p:.2f}%)"),
            ("Mean / Median Stay", f"{ov['mean_obs']:.2f}h / {ov['median_obs']:.1f}h"),
            ("Stay Range (Min - Max)", f"{ov['min_obs']}h – {ov['max_obs']}h"),
        ]
        for label, val in entries:
            line = QFrame()
            line.setStyleSheet(
                f"border-bottom: 1px solid {THEME_COLORS['border']}; padding-bottom: 4px; background: transparent;"
            )
            hl = QHBoxLayout(line)
            hl.setContentsMargins(0, 2, 0, 6)
            k_lbl = QLabel(label)
            k_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9pt; border: none;")
            v_lbl = QLabel(val)
            v_lbl.setStyleSheet(f"color: {THEME_COLORS['text_main']}; font-size: 9pt; font-weight: 700; border: none;")
            hl.addWidget(k_lbl)
            hl.addStretch()
            hl.addWidget(v_lbl)
            self.info_rows_layout.addWidget(line)

    def load_dashboard(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.refresh_btn.setEnabled(False)
        self.status_message.emit("Loading clinical dashboard metrics...")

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
        sep_obs = ov["sepsis_positive_obs"]
        non_obs = ov["non_sepsis_obs"]
        tot_obs = ov["total_observations"]

        self.card_total.set_value(f"{tot:,}", f"{tot_obs:,} hourly observations")
        self.card_set_a.set_value(f"{a_cnt:,}", f"{ov['set_a_sepsis_patients']:,} sepsis-positive patients")
        self.card_set_b.set_value(f"{b_cnt:,}", f"{ov['set_b_sepsis_patients']:,} sepsis-positive patients")
        self.card_vars.set_value(f"{ov['total_clinical_variables']}", "8 Vitals • 26 Labs • 6 Demo/ICU")
        self.card_sep_obs.set_value(
            f"{sep_obs:,}",
            f"{100.0 * sep_obs / tot_obs:.2f}% of all hourly observations",
        )
        self.card_non_obs.set_value(
            f"{non_obs:,}",
            f"{100.0 * non_obs / tot_obs:.2f}% of all hourly observations",
        )

        self.status_badge.setText(f"Dataset Ready • {tot:,} CSV Patients")
        self.status_badge.setStyleSheet(
            f"background-color: #F0FDF4; color: {THEME_COLORS['success']}; "
            "border: 1px solid #BBF7D0; border-radius: 14px; padding: 6px 14px; font-weight: 700;"
        )
        self.dataset_status_updated.emit(True, f"Connected\nSet A: {a_cnt:,} | Set B: {b_cnt:,}")
        self._populate_info_card(ov)
        self._render_charts(ov)
        self.status_message.emit(f"Dashboard updated ({tot:,} patients, {tot_obs:,} observations).")

    def _on_failed(self, err: str) -> None:
        self.refresh_btn.setEnabled(True)
        self._set_unavailable(err.strip().splitlines()[0])

    def _set_unavailable(self, reason: str) -> None:
        self.status_badge.setText("Dataset Unavailable")
        self.status_badge.setStyleSheet(
            f"background-color: #FEF2F2; color: {THEME_COLORS['danger']}; "
            "border: 1px solid #FECACA; border-radius: 14px; padding: 6px 14px; font-weight: 700;"
        )
        self.dataset_status_updated.emit(False, f"Unavailable:\n{reason}")
        self.status_message.emit(f"Dataset error: {reason}")

    def _render_charts(self, ov: Dict[str, Any]) -> None:
        # 1. Sepsis vs Non-Sepsis Distribution
        ax1 = self.chart_sepsis.clear_and_get_axes()
        cats = ["Non-Sepsis\nPatients", "Sepsis-Positive\nPatients"]
        vals = [ov["non_sepsis_patients"], ov["sepsis_positive_patients"]]
        bars = ax1.bar(cats, vals, color=[THEME_COLORS["primary"], THEME_COLORS["danger"]], width=0.48)
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                v,
                f"{v:,}",
                ha="center",
                va="bottom",
                color=THEME_COLORS["text_main"],
                fontsize=9,
                fontweight="bold",
            )
        ax1.set_title("Sepsis vs. Non-Sepsis Patient Distribution")
        ax1.set_ylabel("Patients")
        ax1.set_ylim(0, max(vals) * 1.16)
        self.chart_sepsis.draw()

        # 2. Training Set A vs Training Set B Distribution
        ax2 = self.chart_splits.clear_and_get_axes()
        x = np.arange(2)
        non_s = [ov["set_a_non_sepsis_patients"], ov["set_b_non_sepsis_patients"]]
        sep_s = [ov["set_a_sepsis_patients"], ov["set_b_sepsis_patients"]]
        ax2.bar(x, non_s, width=0.44, label="Non-Sepsis", color=THEME_COLORS["primary"])
        ax2.bar(x, sep_s, width=0.44, bottom=non_s, label="Sepsis-Positive", color="#F87171")
        ax2.set_xticks(x)
        ax2.set_xticklabels(["Training Set A", "Training Set B"])
        ax2.set_title("Training Set A vs. Training Set B Distribution")
        ax2.set_ylabel("Patients")
        ChartWidget.style_legend(ax2, loc="upper right")
        self.chart_splits.draw()

        # 3. Missing-Value Overview (Top 12 variables by missingness)
        ax3 = self.chart_missing.clear_and_get_axes()
        clin_df = ov.get("clinical_summary_df")
        if clin_df is not None and not clin_df.empty:
            top_miss = clin_df.sort_values("missing_pct", ascending=False).head(12).iloc[::-1]
            ax3.barh(top_miss["variable"], top_miss["missing_pct"], color=THEME_COLORS["secondary"], alpha=0.88)
            ax3.set_xlim(0, 105)
            ax3.set_title("Missing-Value Overview (Top 12 Highest Missingness)")
            ax3.set_xlabel("Missing Observations (%)")
        else:
            ax3.text(0.5, 0.5, "Clinical summary not found", ha="center", va="center", color=THEME_COLORS["text_secondary"])
        self.chart_missing.draw()

        # 4. Clinical Variable Statistics (Heart Rate distribution)
        ax4 = self.chart_var_dist.clear_and_get_axes()
        hr = ov.get("hr_dist")
        if hr and hr["sepsis_count"] > 0:
            s_vals = hr["sepsis_values"]
            n_vals = hr["non_sepsis_values"]
            lo, hi = np.percentile(np.concatenate([s_vals, n_vals]), [1, 99])
            s_c = s_vals[(s_vals >= lo) & (s_vals <= hi)]
            n_c = n_vals[(n_vals >= lo) & (n_vals <= hi)]
            ax4.hist(n_c, bins=30, density=True, alpha=0.55, color=THEME_COLORS["primary"], label="SepsisLabel=0")
            ax4.hist(s_c, bins=30, density=True, alpha=0.50, color=THEME_COLORS["danger"], label="SepsisLabel=1")
            ax4.set_title("Clinical Variable Statistics — Heart Rate (HR)")
            ax4.set_xlabel("HR (beats/min)")
            ax4.set_ylabel("Density")
            ChartWidget.style_legend(ax4, loc="upper right")
        self.chart_var_dist.draw()

        # 5. Patient Observation Statistics
        ax5 = self.chart_obs_stats.clear_and_get_axes()
        obs = ov["obs_per_patient"]
        clipped = obs[obs <= 120]
        ax5.hist(clipped, bins=40, color=THEME_COLORS["primary"], edgecolor="#FFFFFF", alpha=0.88)
        ax5.axvline(ov["mean_obs"], color=THEME_COLORS["warning"], linestyle="--", linewidth=1.7, label=f"Mean: {ov['mean_obs']:.1f}h")
        ax5.axvline(ov["median_obs"], color=THEME_COLORS["success"], linestyle="-.", linewidth=1.7, label=f"Median: {ov['median_obs']:.1f}h")
        ax5.set_title(
            f"Patient Observation Statistics (Stay Hours <= 120h Shown; Full Range {ov['min_obs']}h–{ov['max_obs']}h)"
        )
        ax5.set_xlabel("Hourly Observations per Patient")
        ax5.set_ylabel("Patient Count")
        ChartWidget.style_legend(ax5, loc="upper right")
        self.chart_obs_stats.draw()
