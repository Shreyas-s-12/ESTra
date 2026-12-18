"""ANALYTICS LAB — Clinical Variable Analysis workspace for ESTra."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from PyQt6.QtCore import pyqtSignal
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
from ui.theme.components import SectionHeader
from ui.theme.light_theme import apply_panel_shadow

VARIABLE_DESCRIPTIONS: Dict[str, str] = {
    "HR": "Heart rate measured at bedside (beats per minute).",
    "O2Sat": "Pulse oximetry arterial oxygen saturation (SpO2, %).",
    "Temp": "Core or peripheral body temperature (degrees Celsius).",
    "SBP": "Systolic arterial blood pressure (mm Hg).",
    "MAP": "Mean arterial blood pressure (mm Hg).",
    "DBP": "Diastolic arterial blood pressure (mm Hg).",
    "Resp": "Respiratory rate (breaths per minute).",
    "EtCO2": "End-tidal carbon dioxide concentration (mm Hg).",
    "BaseExcess": "Arterial excess bicarbonate / acid-base buffer balance (mmol/L).",
    "HCO3": "Serum bicarbonate concentration (mmol/L).",
    "FiO2": "Fraction of inspired oxygen delivered (0.21–1.0).",
    "pH": "Arterial blood hydrogen ion potential (pH units).",
    "PaCO2": "Partial pressure of carbon dioxide in arterial blood (mm Hg).",
    "SaO2": "Oxygen saturation measured from arterial blood gas (%).",
    "AST": "Aspartate aminotransferase hepatic enzyme level (IU/L).",
    "BUN": "Blood urea nitrogen reflecting renal clearance and catabolism (mg/dL).",
    "Alkalinephos": "Serum alkaline phosphatase enzyme level (IU/L).",
    "Calcium": "Total serum calcium concentration (mg/dL).",
    "Chloride": "Serum chloride electrolyte concentration (mmol/L).",
    "Creatinine": "Serum creatinine renal filtration marker (mg/dL).",
    "Bilirubin_direct": "Conjugated (direct) serum bilirubin (mg/dL).",
    "Glucose": "Serum or point-of-care blood glucose (mg/dL).",
    "Lactate": "Serum lactic acid reflecting tissue perfusion and anaerobic metabolism (mmol/L).",
    "Magnesium": "Serum magnesium electrolyte concentration (mmol/dL).",
    "Phosphate": "Serum inorganic phosphate concentration (mg/dL).",
    "Potassium": "Serum potassium electrolyte concentration (mmol/L).",
    "Bilirubin_total": "Total serum bilirubin hepatic clearance marker (mg/dL).",
    "TroponinI": "Cardiac troponin I myocardial injury biomarker (ng/mL).",
    "Hct": "Hematocrit red blood cell volume percentage (%).",
    "Hgb": "Hemoglobin oxygen-carrying protein concentration (g/dL).",
    "PTT": "Partial thromboplastin time coagulation assay (seconds).",
    "WBC": "White blood cell (leukocyte) count (10^3/uL).",
    "Fibrinogen": "Plasma fibrinogen coagulation factor concentration (mg/dL).",
    "Platelets": "Platelet (thrombocyte) count (10^3/uL).",
    "Age": "Patient age at admission (years; 90+ top-coded as 100 in PhysioNet).",
    "Gender": "Patient sex indicator (0 = Female, 1 = Male).",
    "Unit1": "Administrative indicator for Medical ICU (MICU).",
    "Unit2": "Administrative indicator for Surgical ICU (SICU).",
    "HospAdmTime": "Hours elapsed between hospital admission and ICU admission.",
    "ICULOS": "ICU length-of-stay hour index since ICU admission.",
}


class ClinicalAnalysisPage(QWidget):
    """Analytics Lab for exploring all 40 predictors, telemetry, distributions, and trends."""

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
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        hdr = SectionHeader(
            title="ANALYTICS LAB",
            subtitle="Explore 40 clinical predictors across availability, descriptive telemetry, distributions, correlations, and hourly trends.",
            uppercase_kicker="CLINICAL VARIABLE ANALYSIS",
        )
        root.addWidget(hdr)

        # Variable Selector & Controls
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_panel_shadow(ctrl)
        ctrl_layout = QHBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(14, 9, 14, 9)
        ctrl_layout.setSpacing(10)

        ctrl_layout.addWidget(QLabel("Select Variable:"))
        self.var_combo = QComboBox()
        self.var_combo.addItems(CLINICAL_COLUMNS)
        self.var_combo.currentTextChanged.connect(self._on_variable_changed)
        ctrl_layout.addWidget(self.var_combo)

        ctrl_layout.addWidget(QLabel("Patient Dataset:"))
        self.trend_ds_combo = QComboBox()
        self.trend_ds_combo.addItems(["Training Set A", "Training Set B"])
        ctrl_layout.addWidget(self.trend_ds_combo)

        ctrl_layout.addWidget(QLabel("Patient ID:"))
        self.trend_pid_edit = QLineEdit("p000009")
        self.trend_pid_edit.setFixedWidth(115)
        ctrl_layout.addWidget(self.trend_pid_edit)

        self.update_trend_btn = QPushButton("Update Trend")
        self.update_trend_btn.setObjectName("PrimaryBtn")
        self.update_trend_btn.clicked.connect(self._update_patient_trend)
        ctrl_layout.addWidget(self.update_trend_btn)
        ctrl_layout.addStretch()
        root.addWidget(ctrl)

        # Selected Variable Telemetry Strip (Name, Description, Dtype, Available, Missing%, Mean, SD, Min, Max)
        self.telemetry_card = QFrame()
        self.telemetry_card.setObjectName("Card")
        apply_panel_shadow(self.telemetry_card)
        t_lay = QVBoxLayout(self.telemetry_card)
        t_lay.setContentsMargins(14, 10, 14, 10)
        t_lay.setSpacing(6)

        top_t = QHBoxLayout()
        self.sel_var_title = QLabel("HR — Heart Rate")
        self.sel_var_title.setStyleSheet(f"font-size: 11pt; font-weight: 700; color: {THEME_COLORS['primary']};")
        self.sel_var_desc = QLabel(VARIABLE_DESCRIPTIONS["HR"])
        self.sel_var_desc.setStyleSheet(f"font-size: 9pt; color: {THEME_COLORS['text_secondary']};")
        top_t.addWidget(self.sel_var_title)
        top_t.addSpacing(8)
        top_t.addWidget(self.sel_var_desc, 1)
        t_lay.addLayout(top_t)

        stat_grid = QGridLayout()
        stat_grid.setSpacing(8)
        self._stat_labels: Dict[str, QLabel] = {}
        stat_keys = [
            ("Dtype", "dtype"),
            ("Available Obs", "avail"),
            ("Missing %", "miss"),
            ("Mean", "mean"),
            ("Std Dev", "sd"),
            ("Minimum", "min"),
            ("Maximum", "max"),
        ]
        for idx, (label, key) in enumerate(stat_keys):
            cell = QFrame()
            cell.setStyleSheet(
                f"background-color: {THEME_COLORS['bg_card_alt']}; border: 1px solid {THEME_COLORS['border']}; border-radius: 6px;"
            )
            cl = QVBoxLayout(cell)
            cl.setContentsMargins(8, 5, 8, 5)
            cl.setSpacing(1)
            kl = QLabel(label)
            kl.setStyleSheet(f"font-size: 7.5pt; font-weight: 600; color: {THEME_COLORS['text_muted']}; border: none;")
            vl = QLabel("--")
            vl.setStyleSheet(f"font-size: 9.5pt; font-weight: 700; color: {THEME_COLORS['text_main']}; border: none;")
            cl.addWidget(kl)
            cl.addWidget(vl)
            self._stat_labels[key] = vl
            stat_grid.addWidget(cell, 0, idx)
        t_lay.addLayout(stat_grid)
        root.addWidget(self.telemetry_card)

        # Tabs: Overview Table | Selected Variable & Trend | Missingness & Correlation
        tabs = QTabWidget()

        tab_tbl = QWidget()
        tbl_layout = QVBoxLayout(tab_tbl)
        tbl_layout.setContentsMargins(10, 10, 10, 10)
        self.table_model = PandasTableModel(highlight_missing=True, highlight_sepsis=False)
        self.table_view = DataTableView()
        self.table_view.setModel(self.table_model)
        self.table_view.selectionModel().selectionChanged.connect(self._on_table_row_selected)
        tbl_layout.addWidget(self.table_view)
        tabs.addTab(tab_tbl, "Variable Overview Table")

        tab_dist = QWidget()
        dist_grid = QGridLayout(tab_dist)
        dist_grid.setContentsMargins(10, 10, 10, 10)
        dist_grid.setSpacing(12)
        self.chart_dist = ChartWidget((5.6, 3.6))
        self.chart_box = ChartWidget((5.2, 3.6))
        self.chart_trend = ChartWidget((10.8, 3.0))
        dist_grid.addWidget(self.chart_dist, 0, 0)
        dist_grid.addWidget(self.chart_box, 0, 1)
        dist_grid.addWidget(self.chart_trend, 1, 0, 1, 2)
        tabs.addTab(tab_dist, "Selected Variable && Patient Trend")

        tab_corr = QWidget()
        corr_grid = QHBoxLayout(tab_corr)
        corr_grid.setContentsMargins(10, 10, 10, 10)
        corr_grid.setSpacing(12)
        self.chart_missing = ChartWidget((5.8, 5.0))
        self.chart_corr = ChartWidget((6.2, 5.0))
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
        self._update_selected_telemetry(self.var_combo.currentText())
        self._render_missing_chart()
        self._render_corr_heatmap()
        self._render_variable_distribution(res["dist"])
        self._update_patient_trend()
        self.status_message.emit("Analytics Lab ready (40 clinical predictors).")

    def _update_selected_telemetry(self, var_name: str) -> None:
        if self._overview_df.empty:
            return
        match = self._overview_df[self._overview_df["Variable"] == var_name]
        if match.empty:
            return
        r = match.iloc[0]
        full_name = str(r.get("Full Name", var_name))
        self.sel_var_title.setText(f"{var_name} — {full_name}")
        self.sel_var_desc.setText(VARIABLE_DESCRIPTIONS.get(var_name, full_name))

        sd_col = "SD (All)" if "SD (All)" in r.index else ("SD (Sample)" if "SD (Sample)" in r.index else "Sepsis SD")
        min_col = "Min" if "Min" in r.index else "Min (Sample)"
        max_col = "Max" if "Max" in r.index else "Max (Sample)"

        self._stat_labels["dtype"].setText(str(r.get("Dtype", "float64")))
        self._stat_labels["avail"].setText(f"{int(r['Non-Null Obs']):,}")
        self._stat_labels["miss"].setText(f"{float(r['Missing %']):.2f}%")
        self._stat_labels["mean"].setText(f"{float(r['Mean (All)']):.3f}" if pd.notna(r.get("Mean (All)")) else "--")
        self._stat_labels["sd"].setText(f"{float(r[sd_col]):.3f}" if sd_col in r.index and pd.notna(r[sd_col]) else "--")
        self._stat_labels["min"].setText(f"{float(r[min_col]):.3f}" if min_col in r.index and pd.notna(r[min_col]) else "--")
        self._stat_labels["max"].setText(f"{float(r[max_col]):.3f}" if max_col in r.index and pd.notna(r[max_col]) else "--")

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
        self._update_selected_telemetry(var_name)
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

        ax1 = self.chart_dist.clear_and_get_axes()
        if s_vals.size > 0 and n_vals.size > 0:
            lo, hi = np.percentile(np.concatenate([s_vals, n_vals]), [1, 99])
            if hi <= lo:
                lo, hi = float(np.min(n_vals)), float(np.max(n_vals)) + 1e-6
            s_c = s_vals[(s_vals >= lo) & (s_vals <= hi)]
            n_c = n_vals[(n_vals >= lo) & (n_vals <= hi)]
            ax1.hist(n_c, bins=30, density=True, alpha=0.55, color=THEME_COLORS["primary"], label=f"SepsisLabel=0 (n={len(n_vals):,})")
            ax1.hist(s_c, bins=30, density=True, alpha=0.50, color=THEME_COLORS["danger"], label=f"SepsisLabel=1 (n={len(s_vals):,})")
            ChartWidget.style_legend(ax1, loc="upper right", fontsize=8)
        else:
            ax1.text(0.5, 0.5, "Insufficient observations in sample", ha="center", va="center", color=THEME_COLORS["text_secondary"])
        ax1.set_title(f"{var} — Sepsis vs. Non-Sepsis Distribution")
        ax1.set_xlabel(var)
        ax1.set_ylabel("Density")
        self.chart_dist.draw()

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
            ax.plot(valid["Hour"], valid[var], marker="o", markersize=4, linewidth=2.0, color=THEME_COLORS["primary"], label=var)
        else:
            ax.text(0.5, 0.5, f"No recorded {var} values for {pid}", ha="center", va="center", color=THEME_COLORS["text_secondary"])

        sep_rows = df_t[df_t["SepsisLabel"] == 1]
        if not sep_rows.empty:
            ax.axvspan(sep_rows["Hour"].min(), sep_rows["Hour"].max(), color=THEME_COLORS["danger"], alpha=0.14, label="SepsisLabel=1 Window")

        ax.set_title(f"Patient {pid} ({ds}) — {var} Hourly Trajectory")
        ax.set_xlabel("ICU Hour")
        ax.set_ylabel(var)
        ChartWidget.style_legend(ax, loc="best", fontsize=8)
        self.chart_trend.draw()

    def _render_missing_chart(self) -> None:
        if self._overview_df.empty:
            return
        ax = self.chart_missing.clear_and_get_axes()
        ordered = self._overview_df.sort_values("Missing %", ascending=True).tail(24)
        ax.barh(ordered["Variable"], ordered["Missing %"], color=THEME_COLORS["cyan"], alpha=0.9)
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
        clean_err = err.strip()
        short = clean_err.splitlines()[0] if clean_err else "Unknown Clinical Analysis error"
        self.status_message.emit(f"Clinical Analysis Error: {short}")
        QMessageBox.warning(self, "Clinical Analysis Error", clean_err)
