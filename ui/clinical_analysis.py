"""Clinical Variable Analysis page with 40-predictor table and interactive charts."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from backend.clinical_analysis import (
    get_correlation_matrix,
    get_full_min_max_table,
    get_patient_variable_trend,
    get_variable_distribution,
)
from backend.utils import WorkerThread
from config import CLINICAL_COLUMNS, THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel


class ClinicalAnalysisPage(QWidget):
    """Dedicated page for exploring all 40 clinical variables, distributions, and correlations."""

    status_message = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._overview_df = pd.DataFrame()
        self._corr_df = pd.DataFrame()
        self._worker: Optional[WorkerThread] = None
        self._build_ui()
        self.load_initial_analysis()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        t_col = QVBoxLayout()
        title = QLabel("Clinical Variable Analysis (40 Predictors)")
        title.setStyleSheet(f"font-size: 16pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        sub = QLabel(
            "Inspect variable availability, summary statistics, Sepsis vs Non-Sepsis distributions, correlations, and patient hourly trends. "
            "Note: Availability and statistical association do not establish causal or ML predictive importance."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9pt;")
        t_col.addWidget(title)
        t_col.addWidget(sub)
        hdr.addLayout(t_col)
        root.addLayout(hdr)

        # Variable & Trend Controls
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        ctrl_layout = QHBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(12, 10, 12, 10)
        ctrl_layout.setSpacing(10)

        ctrl_layout.addWidget(QLabel("Select Variable:"))
        self.var_combo = QComboBox()
        self.var_combo.addItems(CLINICAL_COLUMNS)
        self.var_combo.currentTextChanged.connect(self._on_variable_changed)
        ctrl_layout.addWidget(self.var_combo)

        ctrl_layout.addWidget(QLabel("Trend Patient Dataset:"))
        self.trend_ds_combo = QComboBox()
        self.trend_ds_combo.addItems(["Training Set A", "Training Set B"])
        ctrl_layout.addWidget(self.trend_ds_combo)

        ctrl_layout.addWidget(QLabel("Patient ID:"))
        self.trend_pid_edit = QLineEdit("p000009")
        self.trend_pid_edit.setMaximumWidth(120)
        ctrl_layout.addWidget(self.trend_pid_edit)

        self.update_trend_btn = QPushButton("Update Trend")
        self.update_trend_btn.setObjectName("PrimaryBtn")
        self.update_trend_btn.clicked.connect(self._update_patient_trend)
        ctrl_layout.addWidget(self.update_trend_btn)

        ctrl_layout.addStretch()
        self.var_stats_lbl = QLabel("Loading variable overview...")
        self.var_stats_lbl.setStyleSheet(f"color: {THEME_COLORS['secondary']}; font-weight: 600;")
        ctrl_layout.addWidget(self.var_stats_lbl)
        root.addWidget(ctrl)

        # Tabs: Overview Table | Selected Variable & Trend | Missingness & Correlation
        tabs = QTabWidget()

        # Tab 1: 40-Variable Summary Table
        tab_tbl = QWidget()
        tbl_layout = QVBoxLayout(tab_tbl)
        self.table_model = PandasTableModel(highlight_missing=True, highlight_sepsis=False)
        self.table_view = DataTableView()
        self.table_view.setModel(self.table_model)
        self.table_view.selectionModel().selectionChanged.connect(self._on_table_row_selected)
        tbl_layout.addWidget(self.table_view)
        tabs.addTab(tab_tbl, "Variable Overview Table")

        # Tab 2: Selected Variable Distribution + Sepsis Comparison + Hourly Trend
        tab_dist = QWidget()
        dist_grid = QGridLayout(tab_dist)
        dist_grid.setSpacing(10)
        self.chart_dist = ChartWidget((5.6, 3.8))
        self.chart_box = ChartWidget((5.2, 3.8))
        self.chart_trend = ChartWidget((10.8, 3.2))
        dist_grid.addWidget(self.chart_dist, 0, 0)
        dist_grid.addWidget(self.chart_box, 0, 1)
        dist_grid.addWidget(self.chart_trend, 1, 0, 1, 2)
        tabs.addTab(tab_dist, "Selected Variable && Patient Trend")

        # Tab 3: Missing-Value Percentage Chart & Correlation Heatmap
        tab_corr = QWidget()
        corr_grid = QHBoxLayout(tab_corr)
        corr_grid.setSpacing(10)
        self.chart_missing = ChartWidget((5.8, 5.2))
        self.chart_corr = ChartWidget((6.2, 5.2))
        corr_grid.addWidget(self.chart_missing)
        corr_grid.addWidget(self.chart_corr)
        tabs.addTab(tab_corr, "Missingness && Correlation Heatmap")

        root.addWidget(tabs, 1)

    def load_initial_analysis(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.status_message.emit("Loading clinical variable statistics...")

        def _load() -> Dict[str, Any]:
            ov = get_full_min_max_table()
            corr = get_correlation_matrix()
            dist = get_variable_distribution(self.var_combo.currentText())
            return {"overview": ov, "corr": corr, "dist": dist}

        self._worker = WorkerThread(_load)
        self._worker.finished_result.connect(self._on_initial_loaded)
        self._worker.failed.connect(self._on_error)
        self._worker.start()

    def _on_initial_loaded(self, res: Dict[str, Any]) -> None:
        self._overview_df = res["overview"]
        self._corr_df = res["corr"]
        self.table_model.set_dataframe(self._overview_df)
        self._render_missing_chart()
        self._render_corr_heatmap()
        self._render_variable_distribution(res["dist"])
        self._update_patient_trend()
        self.status_message.emit("Clinical variable analysis ready (40 predictors).")

    def _on_table_row_selected(self) -> None:
        sel = self.table_view.selectionModel().selectedRows()
        if not sel:
            return
        row_idx = sel[0].row()
        df = self.table_model.dataframe()
        if 0 <= row_idx < len(df):
            var_name = str(df.iloc[row_idx]["Variable"])
            if var_name in CLINICAL_COLUMNS and var_name != self.var_combo.currentText():
                self.var_combo.setCurrentText(var_name)

    def _on_variable_changed(self, var_name: str) -> None:
        if not var_name or self._overview_df.empty:
            return
        try:
            dist = get_variable_distribution(var_name)
            self._render_variable_distribution(dist)
            self._update_patient_trend()
        except Exception as exc:  # noqa: BLE001
            self.status_message.emit(f"Error loading {var_name}: {exc}")

    def _render_variable_distribution(self, dist: Dict[str, Any]) -> None:
        var = dist["variable"]
        s_vals = dist["sepsis_values"]
        n_vals = dist["non_sepsis_values"]
        self.var_stats_lbl.setText(
            f"{var} ({dist['category']}) • Sepsis Med: {dist['sepsis_median']:.2f} vs Non-Sepsis Med: {dist['non_sepsis_median']:.2f}"
            if s_vals.size and n_vals.size
            else f"{var} ({dist['category']})"
        )

        # Distribution Histogram
        ax1 = self.chart_dist.clear_and_get_axes()
        if s_vals.size > 0 and n_vals.size > 0:
            lo, hi = np.percentile(np.concatenate([s_vals, n_vals]), [1, 99])
            if hi <= lo:
                lo, hi = float(np.min(n_vals)), float(np.max(n_vals)) + 1e-6
            s_c = s_vals[(s_vals >= lo) & (s_vals <= hi)]
            n_c = n_vals[(n_vals >= lo) & (n_vals <= hi)]
            ax1.hist(n_c, bins=30, density=True, alpha=0.55, color=THEME_COLORS["secondary"], label=f"SepsisLabel=0 (n={len(n_vals):,})")
            ax1.hist(s_c, bins=30, density=True, alpha=0.55, color=THEME_COLORS["danger"], label=f"SepsisLabel=1 (n={len(s_vals):,})")
            ax1.legend(facecolor="#111C2E", edgecolor=THEME_COLORS["border"], labelcolor=THEME_COLORS["text_main"], fontsize=8)
        else:
            ax1.text(0.5, 0.5, "Insufficient observations in sample", ha="center", va="center", color=THEME_COLORS["text_secondary"])
        ax1.set_title(f"{var} — Sepsis vs. Non-Sepsis Distribution")
        ax1.set_xlabel(var)
        ax1.set_ylabel("Density")
        self.chart_dist.draw()

        # Boxplot Comparison
        ax2 = self.chart_box.clear_and_get_axes()
        if s_vals.size > 0 and n_vals.size > 0:
            bp = ax2.boxplot(
                [n_vals, s_vals],
                tick_labels=["Non-Sepsis\n(SepsisLabel=0)", "Sepsis\n(SepsisLabel=1)"],
                patch_artist=True,
                showfliers=False,
            )
            colors_bp = [THEME_COLORS["primary"], THEME_COLORS["danger"]]
            for patch, col in zip(bp["boxes"], colors_bp):
                patch.set_facecolor(col)
                patch.set_alpha(0.75)
            for elem in ("whiskers", "caps"):
                for item in bp[elem]:
                    item.set_color(THEME_COLORS["text_secondary"])
            for med in bp["medians"]:
                med.set_color("#FFFFFF")
                med.set_linewidth(1.8)
        ax2.set_title(f"{var} — Group Comparison (Outliers Suppressed)")
        ax2.set_ylabel(var)
        self.chart_box.draw()

    def _update_patient_trend(self) -> None:
        var = self.var_combo.currentText()
        ds = self.trend_ds_combo.currentText()
        pid = self.trend_pid_edit.text().strip()
        if not pid:
            return
        try:
            df_t = get_patient_variable_trend(ds, pid, var)
        except Exception as exc:  # noqa: BLE001
            ax = self.chart_trend.clear_and_get_axes()
            ax.text(0.5, 0.5, f"Could not load {pid}: {exc}", ha="center", va="center", color=THEME_COLORS["warning"])
            self.chart_trend.draw()
            return

        ax = self.chart_trend.clear_and_get_axes()
        valid = df_t.dropna(subset=[var])
        if not valid.empty:
            ax.plot(valid["Hour"], valid[var], marker="o", markersize=4, linewidth=1.8, color=THEME_COLORS["secondary"], label=var)
        else:
            ax.text(0.5, 0.5, f"No recorded {var} values for {pid}", ha="center", va="center", color=THEME_COLORS["text_secondary"])

        sep_rows = df_t[df_t["SepsisLabel"] == 1]
        if not sep_rows.empty:
            ax.axvspan(sep_rows["Hour"].min(), sep_rows["Hour"].max(), color=THEME_COLORS["danger"], alpha=0.22, label="SepsisLabel=1 Window")

        ax.set_title(f"Patient {pid} ({ds}) — {var} Hourly Trajectory")
        ax.set_xlabel("ICU Hour")
        ax.set_ylabel(var)
        ax.legend(facecolor="#111C2E", edgecolor=THEME_COLORS["border"], labelcolor=THEME_COLORS["text_main"], fontsize=8)
        self.chart_trend.draw()

    def _render_missing_chart(self) -> None:
        if self._overview_df.empty:
            return
        ax = self.chart_missing.clear_and_get_axes()
        ordered = self._overview_df.sort_values("Missing %", ascending=True).tail(24)
        ax.barh(ordered["Variable"], ordered["Missing %"], color=THEME_COLORS["warning"], alpha=0.9)
        ax.set_xlim(0, 105)
        ax.set_title("Top 24 Variables by Missing Percentage")
        ax.set_xlabel("Missing Observations (%)")
        self.chart_missing.draw()

    def _render_corr_heatmap(self) -> None:
        if self._corr_df.empty:
            return
        ax = self.chart_corr.clear_and_get_axes()
        corr = self._corr_df.to_numpy(dtype=float)
        im = ax.imshow(corr, cmap="coolwarm", vmin=-0.85, vmax=0.85, aspect="auto")
        labels = list(self._corr_df.columns)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.grid(False)
        ax.set_title("Patient-Level Spearman Correlation Heatmap")
        cbar = self.chart_corr.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors=THEME_COLORS["text_secondary"], labelsize=8)
        self.chart_corr.draw()

    def _on_error(self, err: str) -> None:
        first_line = err.strip().splitlines()[0]
        QMessageBox.warning(self, "Clinical Analysis Error", first_line)
