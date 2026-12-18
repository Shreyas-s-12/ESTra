"""CLINICAL INTELLIGENCE CENTER (Overview) page for ESTra."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from backend.clinical_analysis import get_variable_distribution
from backend.dataset_manager import get_dashboard_overview, get_dataset_validation_summary, get_system_status_checks
from backend.xgboost_model import get_centralized_model_status
from backend.utils import WorkerThread
from config import (
    EVALUATION_METRICS_JSON,
    MODEL_METADATA_PATH,
    THEME_COLORS,
    XGBOOST_MODEL_PATH,
)
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.metric_card import MetricCard
from ui.theme.components import SectionHeader, StatusPill
from ui.theme.light_theme import apply_panel_shadow


class DashboardPage(QWidget):
    """Clinical Intelligence Center displaying live cohort telemetry, model state, and charts."""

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
        root.setContentsMargins(20, 16, 20, 20)
        root.setSpacing(14)

        # Header
        hdr = SectionHeader(
            title="CLINICAL INTELLIGENCE CENTER",
            subtitle="A unified workspace for clinical time-series analysis and early sepsis prediction.",
            uppercase_kicker="REAL-TIME COHORT & MODEL TELEMETRY",
        )
        root.addWidget(hdr)

        # Horizontal Dataset & Model Status Strip
        strip = QFrame()
        strip.setObjectName("SubtlePanel")
        strip_lay = QHBoxLayout(strip)
        strip_lay.setContentsMargins(14, 9, 14, 9)
        strip_lay.setSpacing(10)

        self.pill_dataset = StatusPill("Dataset: Checking...", "neutral")
        self.pill_set_a = StatusPill("Set A: --", "neutral")
        self.pill_set_b = StatusPill("Set B: --", "neutral")
        self.pill_total = StatusPill("Patients: --", "neutral")
        self.pill_model = StatusPill("Model: Checking...", "neutral")
        for p in (self.pill_dataset, self.pill_set_a, self.pill_set_b, self.pill_total, self.pill_model):
            strip_lay.addWidget(p)
        strip_lay.addStretch()
        root.addWidget(strip)

        # 6 Compact Metric Panels
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(12)
        self.card_total = MetricCard(
            "Total Patients", "--", "Combined ICU cohort",
            accent_color=THEME_COLORS["primary"], icon_name="users", icon_bg=THEME_COLORS["light_blue"],
        )
        self.card_vars = MetricCard(
            "Clinical Variables", "--", "8 Vitals • 26 Labs • 6 Demo/ICU",
            accent_color=THEME_COLORS["cyan"], icon_name="pulse", icon_bg=THEME_COLORS["light_cyan"],
        )
        self.card_sep_obs = MetricCard(
            "Sepsis-Positive Observations", "--", "SepsisLabel = 1 hourly rows",
            accent_color=THEME_COLORS["danger"], icon_name="alert", icon_bg="#FEF2F2",
        )
        self.card_non_obs = MetricCard(
            "Non-Sepsis Observations", "--", "SepsisLabel = 0 hourly rows",
            accent_color=THEME_COLORS["success"], icon_name="check", icon_bg="#F0FDF4",
        )
        self.card_set_a = MetricCard(
            "Training Set A", "--", "Hospital System A",
            accent_color=THEME_COLORS["primary"], icon_name="database", icon_bg=THEME_COLORS["light_blue"],
        )
        self.card_set_b = MetricCard(
            "Training Set B", "--", "Hospital System B",
            accent_color=THEME_COLORS["secondary"], icon_name="database", icon_bg=THEME_COLORS["light_blue"],
        )
        for idx, card in enumerate(
            [self.card_total, self.card_vars, self.card_sep_obs, self.card_non_obs, self.card_set_a, self.card_set_b]
        ):
            kpi_grid.addWidget(card, idx // 3, idx % 3)
        root.addLayout(kpi_grid)

        # Main Analytical Workspace (Structured Two-Column Layout)
        main_cols = QHBoxLayout()
        main_cols.setSpacing(14)

        # LEFT COLUMN: Sepsis vs Non-Sepsis | Dataset Distribution | Patient Observation Stats
        left_col = QVBoxLayout()
        left_col.setSpacing(12)
        self.chart_sepsis = ChartWidget((5.6, 3.0))
        self.chart_splits = ChartWidget((5.6, 3.0))
        self.chart_obs_stats = ChartWidget((5.6, 3.0))
        left_col.addWidget(self.chart_sepsis)
        left_col.addWidget(self.chart_splits)
        left_col.addWidget(self.chart_obs_stats)
        main_cols.addLayout(left_col, 1)

        # RIGHT COLUMN: Missing-Value Overview | Clinical Variable Summary | Model Availability & Training Status
        right_col = QVBoxLayout()
        right_col.setSpacing(12)
        self.chart_missing = ChartWidget((5.6, 3.2))
        right_col.addWidget(self.chart_missing)

        # Clinical Variable Summary Compact Table Panel
        var_panel = QFrame()
        var_panel.setObjectName("Card")
        apply_panel_shadow(var_panel)
        vp_lay = QVBoxLayout(var_panel)
        vp_lay.setContentsMargins(14, 12, 14, 12)
        vp_lay.setSpacing(6)
        vp_hdr = QLabel("Clinical Variable Summary (Key Predictors)")
        vp_hdr.setStyleSheet(f"font-size: 10.2pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        vp_lay.addWidget(vp_hdr)
        self.var_summary_model = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.var_summary_table = DataTableView()
        self.var_summary_table.setModel(self.var_summary_model)
        self.var_summary_table.setMinimumHeight(210)
        self.var_summary_table.setMaximumHeight(245)
        vp_lay.addWidget(self.var_summary_table)
        right_col.addWidget(var_panel)

        # Model Availability & Last Training Status Panel
        self.model_status_panel = QFrame()
        self.model_status_panel.setObjectName("Card")
        apply_panel_shadow(self.model_status_panel)
        ms_lay = QVBoxLayout(self.model_status_panel)
        ms_lay.setContentsMargins(14, 12, 14, 12)
        ms_lay.setSpacing(6)
        ms_hdr = QLabel("Model Availability & Last Training Status")
        ms_hdr.setStyleSheet(f"font-size: 10.2pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        ms_lay.addWidget(ms_hdr)
        self.model_status_rows = QVBoxLayout()
        self.model_status_rows.setSpacing(4)
        ms_lay.addLayout(self.model_status_rows)
        ms_lay.addStretch()
        right_col.addWidget(self.model_status_panel)

        main_cols.addLayout(right_col, 1)
        root.addLayout(main_cols)

        # Lower Analytical Section: Clinical Variable Distribution | Dataset Quality Overview | Model Performance Summary
        lower_row = QHBoxLayout()
        lower_row.setSpacing(14)

        self.chart_var_dist = ChartWidget((5.2, 3.1))
        lower_row.addWidget(self.chart_var_dist, 4)

        self.quality_panel = QFrame()
        self.quality_panel.setObjectName("Card")
        apply_panel_shadow(self.quality_panel)
        qp_lay = QVBoxLayout(self.quality_panel)
        qp_lay.setContentsMargins(14, 12, 14, 12)
        qp_lay.setSpacing(6)
        qp_hdr = QLabel("Dataset Validation & Pipeline Verification")
        qp_hdr.setStyleSheet(f"font-size: 10.2pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        qp_lay.addWidget(qp_hdr)
        self.quality_rows = QVBoxLayout()
        self.quality_rows.setSpacing(4)
        qp_lay.addLayout(self.quality_rows)
        qp_lay.addStretch()
        lower_row.addWidget(self.quality_panel, 3)

        self.perf_panel = QFrame()
        self.perf_panel.setObjectName("Card")
        apply_panel_shadow(self.perf_panel)
        pp_lay = QVBoxLayout(self.perf_panel)
        pp_lay.setContentsMargins(14, 12, 14, 12)
        pp_lay.setSpacing(6)
        pp_hdr = QLabel("Model Performance Summary (Test Set)")
        pp_hdr.setStyleSheet(f"font-size: 10.2pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        pp_lay.addWidget(pp_hdr)
        self.perf_rows = QVBoxLayout()
        self.perf_rows.setSpacing(4)
        pp_lay.addLayout(self.perf_rows)
        pp_lay.addStretch()
        lower_row.addWidget(self.perf_panel, 3)

        root.addLayout(lower_row)

    @staticmethod
    def _fill_kv_layout(target_layout: QVBoxLayout, pairs: list[tuple[str, str]]) -> None:
        while target_layout.count():
            item = target_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                while item.layout().count():
                    sub = item.layout().takeAt(0)
                    if sub.widget():
                        sub.widget().deleteLater()

        for label, val in pairs:
            row = QFrame()
            row.setStyleSheet(f"border-bottom: 1px solid {THEME_COLORS['border']}; background: transparent;")
            hl = QHBoxLayout(row)
            hl.setContentsMargins(0, 3, 0, 5)
            k_lbl = QLabel(label)
            k_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 8.6pt; border: none;")
            v_lbl = QLabel(val)
            v_lbl.setStyleSheet(f"color: {THEME_COLORS['text_main']}; font-size: 8.6pt; font-weight: 700; border: none;")
            hl.addWidget(k_lbl)
            hl.addStretch()
            hl.addWidget(v_lbl)
            target_layout.addWidget(row)

    def load_dashboard(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.status_message.emit("Loading Clinical Intelligence Center metrics...")

        def _fetch() -> Dict[str, Any]:
            ov = get_dashboard_overview()
            if ov.get("available"):
                ov["hr_dist"] = get_variable_distribution("HR")
                ov["validation"] = get_dataset_validation_summary()
            return ov

        self._worker = WorkerThread(_fetch)
        self._worker.finished_result.connect(self._on_loaded)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_loaded(self, ov: Dict[str, Any]) -> None:
        if not ov.get("available"):
            diag = ov.get("diagnostic_message") or "Dataset discovery reported zero patient CSV/PSV files."
            self._set_unavailable(diag)
            return

        tot = ov["total_patients"]
        a_cnt = ov["set_a_patients"]
        b_cnt = ov["set_b_patients"]
        sep_obs = ov["sepsis_positive_obs"]
        non_obs = ov["non_sepsis_obs"]
        tot_obs = ov["total_observations"]

        # Status strip
        st_info = ov.get("status", {})
        c_cnt = int(st_info.get("total_csv_count", 0))
        p_cnt = int(st_info.get("total_psv_count", 0))
        fmt_lbl = "CSV + PSV" if (c_cnt > 0 and p_cnt > 0) else ("CSV" if c_cnt > 0 else "PSV")
        self.pill_dataset.set_state(f"Dataset: Available ({fmt_lbl})", "success")
        self.pill_set_a.set_state(f"Set A: {a_cnt:,} files", "info")
        self.pill_set_b.set_state(f"Set B: {b_cnt:,} files", "cyan")
        self.pill_total.set_state(f"Total Patients: {tot:,}", "neutral")

        # 6 Compact Metric Panels
        self.card_total.set_value(f"{tot:,}", f"{tot_obs:,} hourly observations")
        self.card_vars.set_value(f"{ov['total_clinical_variables']}", "Excl. SepsisLabel target")
        self.card_sep_obs.set_value(f"{sep_obs:,}", f"{100.0 * sep_obs / tot_obs:.2f}% of hourly rows")
        self.card_non_obs.set_value(f"{non_obs:,}", f"{100.0 * non_obs / tot_obs:.2f}% of hourly rows")
        self.card_set_a.set_value(f"{a_cnt:,}", f"{ov['set_a_sepsis_patients']:,} sepsis-positive patients")
        self.card_set_b.set_value(f"{b_cnt:,}", f"{ov['set_b_sepsis_patients']:,} sepsis-positive patients")

        self.dataset_status_updated.emit(True, f"Connected\nSet A: {a_cnt:,} | Set B: {b_cnt:,}")
        self._populate_clinical_var_summary(ov)
        self._populate_quality_panel(ov)
        self._populate_model_panels()
        self._render_charts(ov)
        self.status_message.emit(f"Clinical Intelligence Center updated ({tot:,} patients).")

    def _populate_clinical_var_summary(self, ov: Dict[str, Any]) -> None:
        clin_df = ov.get("clinical_summary_df")
        if clin_df is None or clin_df.empty:
            self.var_summary_model.set_dataframe(pd.DataFrame())
            return
        focus_vars = ["HR", "MAP", "SBP", "Resp", "O2Sat", "Temp", "BUN", "Creatinine", "WBC", "Platelets", "Lactate", "ICULOS"]
        sub = clin_df[clin_df["variable"].isin(focus_vars)].copy()
        tbl = pd.DataFrame(
            {
                "Variable": sub["variable"],
                "Avail %": sub["availability_pct"].round(1),
                "Sepsis Mean": sub["obs_sepsis_mean"].round(2),
                "Non-Sep Mean": sub["obs_non_sepsis_mean"].round(2),
                "r_rb": sub["rank_biserial_r"].round(3),
            }
        )
        self.var_summary_model.set_dataframe(tbl.reset_index(drop=True))

    def _populate_quality_panel(self, ov: Dict[str, Any]) -> None:
        val = ov.get("validation") or get_dataset_validation_summary()
        self._fill_kv_layout(
            self.quality_rows,
            [
                ("Raw PSV / Converted CSVs", f"{val['total_raw_psv_files']:,} PSV / {val['total_converted_csv_files']:,} CSV"),
                ("Preprocessed 70:30 CSVs", f"{val['total_preprocessed_split_csvs']:,} files ({val['preprocessing_status']})"),
                ("Unique Patients / Duplicates", f"{val['total_unique_patients']:,} unique ({val['duplicate_patient_ids_count']} dups)"),
                ("Total Hourly Rows / Missing %", f"{val['total_hourly_observations']:,} rows ({val['missing_value_pct']:.2f}%)"),
                ("Sepsis+ / Non-Sepsis Pts", f"{val['sepsis_positive_patients']:,} / {val['non_sepsis_patients']:,}"),
                ("Invalid Patient Files", f"{val['invalid_patient_file_count']:,}"),
                ("70:30 Train / Test Split", f"{val['training_patient_count']:,} / {val['testing_patient_count']:,} ({'Verified' if val['split_70_30_verified'] else 'Check'})"),
            ],
        )

    def _populate_model_panels(self) -> None:
        checks = get_system_status_checks()
        ms = get_centralized_model_status()
        self.pill_model.set_state(ms["header_text"], ms["badge_kind"])
        self.pill_model.setToolTip(ms["detail"])

        if ms["verified"]:
            meta = ms["model_metadata"]
            rounds = meta.get("num_boosted_rounds", "?")
            val_hist = meta.get("eval_history", {}).get("val_logloss", [])
            tr_hist = meta.get("eval_history", {}).get("train_logloss", [])
            loss_val = val_hist[-1] if val_hist else (tr_hist[-1] if tr_hist else None)
            loss_txt = f"{loss_val:.4f}" if loss_val is not None else "--"
            self._fill_kv_layout(
                self.model_status_rows,
                [
                    ("Model Status", ms["status"]),
                    ("Algorithm", f"{meta.get('algorithm', 'XGBClassifier')} ({meta.get('split_ratio', '70/30')})"),
                    ("Dataset Scope", str(meta.get("dataset_scope", "Combined (A + B)"))),
                    ("Last Training Date", str(meta.get("trained_at", "--"))),
                    ("Boosted Rounds", f"{rounds} trees ({meta.get('training_duration_sec', '--')}s)"),
                    ("Train / Holdout Pts", f"{meta.get('train_patients', 0):,} / {meta.get('test_patients', 0):,}"),
                    ("Final Training LogLoss", loss_txt),
                ],
            )
        else:
            self._fill_kv_layout(
                self.model_status_rows,
                [
                    ("Model Status", ms["status"]),
                    ("Diagnostic Detail", ms["detail"]),
                    ("Action Required", "Run 70:30 Preprocessing & Model Training"),
                ],
            )

        # Performance Summary ONLY if a trained model AND real test metrics exist
        if checks["model_trained"] and checks["evaluation_completed"]:
            m = checks["evaluation_metrics"]
            auroc_v = m.get("auroc")
            auprc_v = m.get("auprc")
            self._fill_kv_layout(
                self.perf_rows,
                [
                    ("Evaluation Split", str(m.get("evaluation_split", "Untouched Test Set"))),
                    ("Test Patients / Obs", f"{m.get('test_patients', 0):,} / {m.get('test_observations', 0):,}"),
                    ("AUROC", f"{auroc_v:.4f}" if auroc_v is not None else "N/A"),
                    ("AUPRC", f"{auprc_v:.4f}" if auprc_v is not None else "N/A"),
                    ("Accuracy / Specificity", f"{m.get('accuracy', 0.0):.4f} / {m.get('specificity', 0.0):.4f}"),
                    ("Precision / Recall", f"{m.get('precision', 0.0):.4f} / {m.get('recall_sensitivity', 0.0):.4f}"),
                ],
            )
            return

        self._fill_kv_layout(
            self.perf_rows,
            [
                ("Test Evaluation", "No evaluated model yet"),
                ("Next Step", "Run 'Evaluate on Test Set' on Page 6"),
            ],
        )

    def _on_failed(self, err: str) -> None:
        self._set_unavailable(err.strip())

    def _set_unavailable(self, reason: str) -> None:
        self.pill_dataset.set_state("Dataset: Unavailable", "danger")
        self.pill_dataset.setToolTip(reason)
        short_line = reason.strip().splitlines()[0] if reason.strip() else "Dataset unavailable"
        self.dataset_status_updated.emit(False, f"Unavailable:\n{short_line}")
        self.status_message.emit(f"Dataset error: {short_line}")
        self._fill_kv_layout(
            self.quality_rows,
            [
                ("Dataset Status", "Unavailable — see details"),
                ("Diagnostic Info", reason[:420] + ("..." if len(reason) > 420 else "")),
            ],
        )

    def _render_charts(self, ov: Dict[str, Any]) -> None:
        # 1. Sepsis vs Non-Sepsis Distribution
        ax1 = self.chart_sepsis.clear_and_get_axes()
        cats = ["Non-Sepsis Patients", "Sepsis-Positive Patients"]
        vals = [ov["non_sepsis_patients"], ov["sepsis_positive_patients"]]
        bars = ax1.bar(cats, vals, color=[THEME_COLORS["primary"], THEME_COLORS["danger"]], width=0.45)
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2, v, f"{v:,}",
                ha="center", va="bottom", color=THEME_COLORS["text_main"], fontsize=8.8, fontweight="bold",
            )
        ax1.set_title("Sepsis vs. Non-Sepsis Distribution")
        ax1.set_ylabel("Patients")
        ax1.set_ylim(0, max(vals) * 1.18)
        self.chart_sepsis.draw()

        # 2. Dataset Distribution (Training Set A vs Training Set B)
        ax2 = self.chart_splits.clear_and_get_axes()
        x = np.arange(2)
        non_s = [ov["set_a_non_sepsis_patients"], ov["set_b_non_sepsis_patients"]]
        sep_s = [ov["set_a_sepsis_patients"], ov["set_b_sepsis_patients"]]
        ax2.bar(x, non_s, width=0.42, label="Non-Sepsis", color=THEME_COLORS["primary"])
        ax2.bar(x, sep_s, width=0.42, bottom=non_s, label="Sepsis-Positive", color=THEME_COLORS["cyan"])
        ax2.set_xticks(x)
        ax2.set_xticklabels(["Training Set A", "Training Set B"])
        ax2.set_title("Dataset Distribution (Training Set A vs. B)")
        ax2.set_ylabel("Patients")
        ChartWidget.style_legend(ax2, loc="upper right", fontsize=8)
        self.chart_splits.draw()

        # 3. Patient Observation Statistics
        ax3 = self.chart_obs_stats.clear_and_get_axes()
        obs = ov["obs_per_patient"]
        clipped = obs[obs <= 120]
        ax3.hist(clipped, bins=36, color=THEME_COLORS["primary"], edgecolor="#FFFFFF", alpha=0.88)
        ax3.axvline(ov["mean_obs"], color=THEME_COLORS["warning"], linestyle="--", linewidth=1.6, label=f"Mean: {ov['mean_obs']:.1f}h")
        ax3.axvline(ov["median_obs"], color=THEME_COLORS["cyan"], linestyle="-.", linewidth=1.6, label=f"Median: {ov['median_obs']:.1f}h")
        ax3.set_title(f"Patient Observation Statistics (<=120h; Full Range {ov['min_obs']}h–{ov['max_obs']}h)")
        ax3.set_xlabel("Hourly Observations per Patient")
        ax3.set_ylabel("Patients")
        ChartWidget.style_legend(ax3, loc="upper right", fontsize=8)
        self.chart_obs_stats.draw()

        # 4. Missing-Value Overview (Top 12)
        ax4 = self.chart_missing.clear_and_get_axes()
        clin_df = ov.get("clinical_summary_df")
        if clin_df is not None and not clin_df.empty:
            top_miss = clin_df.sort_values("missing_pct", ascending=False).head(12).iloc[::-1]
            ax4.barh(top_miss["variable"], top_miss["missing_pct"], color=THEME_COLORS["cyan"], alpha=0.9)
            ax4.set_xlim(0, 105)
            ax4.set_title("Missing-Value Overview (Top 12 Sparse Predictors)")
            ax4.set_xlabel("Missing Observations (%)")
        self.chart_missing.draw()

        # 5. Clinical Variable Distribution (Heart Rate)
        ax5 = self.chart_var_dist.clear_and_get_axes()
        hr = ov.get("hr_dist")
        if hr and hr["sepsis_count"] > 0:
            s_vals = hr["sepsis_values"]
            n_vals = hr["non_sepsis_values"]
            lo, hi = np.percentile(np.concatenate([s_vals, n_vals]), [1, 99])
            s_c = s_vals[(s_vals >= lo) & (s_vals <= hi)]
            n_c = n_vals[(n_vals >= lo) & (n_vals <= hi)]
            ax5.hist(n_c, bins=28, density=True, alpha=0.55, color=THEME_COLORS["primary"], label="SepsisLabel=0")
            ax5.hist(s_c, bins=28, density=True, alpha=0.50, color=THEME_COLORS["danger"], label="SepsisLabel=1")
            ax5.set_title("Clinical Variable Distribution (Heart Rate)")
            ax5.set_xlabel("HR (beats/min)")
            ax5.set_ylabel("Density")
            ChartWidget.style_legend(ax5, loc="upper right", fontsize=8)
        self.chart_var_dist.draw()
