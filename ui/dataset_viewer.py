"""Spreadsheet-style Dataset Explorer widget (shared by main app and dataset.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from backend.data_loader import load_patient_df
from backend.dataset_manager import (
    filter_patient_index,
    get_dashboard_overview,
    get_patient_inspection_summary,
    load_paginated_dataset_rows,
)
from backend.export_manager import (
    export_dataframe_csv,
    export_dataset_summary_report,
    export_single_patient_excel,
)
from backend.utils import WorkerThread
from config import ALL_COLUMNS, REPORTS_DIR, THEME_COLORS
from ui.components.data_table import DataTableView, PandasTableModel
from ui.components.metric_card import MetricCard
from ui.styles import apply_card_shadow


class ColumnVisibilityDialog(QDialog):
    """Dialog allowing the user to toggle visible columns in the hourly table."""

    def __init__(
        self, all_columns: List[str], visible_columns: List[str], parent=None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select Visible Columns")
        self.setMinimumSize(360, 480)
        self.checkboxes: Dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        top_btns = QHBoxLayout()
        sel_all = QPushButton("Select All")
        sel_all.clicked.connect(lambda: self._set_all(True))
        sel_core = QPushButton("Core Vitals + SepsisLabel")
        sel_core.clicked.connect(self._select_core)
        top_btns.addWidget(sel_all)
        top_btns.addWidget(sel_core)
        layout.addLayout(top_btns)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        grid = QGridLayout(container)
        vis_set = set(visible_columns)
        for i, col in enumerate(all_columns):
            cb = QCheckBox(col)
            cb.setChecked(col in vis_set)
            self.checkboxes[col] = cb
            grid.addWidget(cb, i // 2, i % 2)
        scroll.setWidget(container)
        layout.addWidget(scroll)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _set_all(self, state: bool) -> None:
        for cb in self.checkboxes.values():
            cb.setChecked(state)

    def _select_core(self) -> None:
        core = {
            "PatientID", "Hour", "Dataset", "HR", "O2Sat", "Temp",
            "SBP", "MAP", "DBP", "Resp", "Age", "Gender", "ICULOS", "SepsisLabel",
        }
        for name, cb in self.checkboxes.items():
            cb.setChecked(name in core)

    def selected_columns(self) -> List[str]:
        return [name for name, cb in self.checkboxes.items() if cb.isChecked()]


class DatasetViewerWidget(QWidget):
    """Interactive spreadsheet-like dataset explorer with lazy patient loading and exports."""

    status_message = pyqtSignal(str)

    PAGE_SIZE = 100

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._filtered_index_df = pd.DataFrame()
        self._current_page = 0
        self._raw_table_df = pd.DataFrame()
        self._current_patient_df = pd.DataFrame()
        self._visible_columns: List[str] = ["PatientID", "Hour", "Dataset"] + ALL_COLUMNS
        self._worker: Optional[WorkerThread] = None

        self._build_ui()
        self.refresh_patient_index()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Dataset Explorer")
        title.setStyleSheet(f"font-size: 19pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        sub = QLabel(
            "Browse Training Set A and Training Set B on demand, inspect complete hourly patient records, and export selected cohorts."
        )
        sub.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9.5pt;")
        title_box.addWidget(title)
        title_box.addWidget(sub)
        hdr.addLayout(title_box)
        hdr.addStretch()

        self.export_summary_btn = QPushButton("Export Summary Report")
        self.export_summary_btn.clicked.connect(self._on_export_summary)
        hdr.addWidget(self.export_summary_btn)
        root.addLayout(hdr)

        # Controls Bar
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        apply_card_shadow(ctrl_card)
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(12, 10, 12, 10)
        ctrl_layout.setSpacing(10)

        ctrl_layout.addWidget(QLabel("Dataset:"))
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItems(["Training Set A", "Training Set B"])
        self.dataset_combo.currentTextChanged.connect(self._on_dataset_changed)
        ctrl_layout.addWidget(self.dataset_combo)

        ctrl_layout.addWidget(QLabel("Sepsis:"))
        self.sepsis_filter_combo = QComboBox()
        self.sepsis_filter_combo.addItems(["All", "Sepsis-Positive", "Non-Sepsis"])
        self.sepsis_filter_combo.currentTextChanged.connect(self.refresh_patient_index)
        ctrl_layout.addWidget(self.sepsis_filter_combo)

        self.patient_search_edit = QLineEdit()
        self.patient_search_edit.setPlaceholderText("Search Patient ID (e.g. p000009)...")
        self.patient_search_edit.setMinimumWidth(190)
        self.patient_search_edit.textChanged.connect(self.refresh_patient_index)
        self.patient_search_edit.returnPressed.connect(self._on_load_typed_patient)
        ctrl_layout.addWidget(self.patient_search_edit)

        self.load_patient_btn = QPushButton("Inspect Patient")
        self.load_patient_btn.setObjectName("PrimaryBtn")
        self.load_patient_btn.clicked.connect(self._on_load_typed_patient)
        ctrl_layout.addWidget(self.load_patient_btn)

        self.preview_batch_btn = QPushButton("Load 25-Patient Preview")
        self.preview_batch_btn.clicked.connect(self._on_load_batch_preview)
        ctrl_layout.addWidget(self.preview_batch_btn)

        ctrl_layout.addStretch()
        root.addWidget(ctrl_card)

        # Main Splitter: Left (Paginated Patient Index) | Right (Hourly Table + Patient Inspection)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Panel: Patient Index
        left_panel = QFrame()
        left_panel.setObjectName("Card")
        apply_card_shadow(left_panel)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(8)

        self.index_title_lbl = QLabel("Patient Directory (Paginated)")
        self.index_title_lbl.setStyleSheet(f"font-weight: 700; font-size: 10pt; color: {THEME_COLORS['primary']};")
        left_layout.addWidget(self.index_title_lbl)

        self.index_model = PandasTableModel(highlight_missing=False, highlight_sepsis=True)
        self.index_table = DataTableView()
        self.index_table.setModel(self.index_model)
        self.index_table.selectionModel().selectionChanged.connect(self._on_index_row_selected)
        left_layout.addWidget(self.index_table)

        page_row = QHBoxLayout()
        self.prev_page_btn = QPushButton("< Prev")
        self.prev_page_btn.clicked.connect(self._prev_page)
        self.page_lbl = QLabel("Page 1 / 1")
        self.page_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.next_page_btn = QPushButton("Next >")
        self.next_page_btn.clicked.connect(self._next_page)
        page_row.addWidget(self.prev_page_btn)
        page_row.addWidget(self.page_lbl, 1)
        page_row.addWidget(self.next_page_btn)
        left_layout.addLayout(page_row)

        splitter.addWidget(left_panel)

        # Right Panel: Inspection KPIs + Hourly Observations Spreadsheet
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        # Inspection cards
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.card_pid = MetricCard("Selected Patient", "--", "Dataset split", THEME_COLORS["primary"], "prediction", THEME_COLORS["light_blue"])
        self.card_obs = MetricCard("Hourly Observations", "--", "ICU stay length", THEME_COLORS["secondary"], "pulse", THEME_COLORS["light_blue"])
        self.card_avail = MetricCard("Available Variables", "--", "Missingness %", THEME_COLORS["warning"], "database", "#FFFBEB")
        self.card_sepsis = MetricCard("SepsisLabel Distribution", "--", "Positive vs Negative hours", THEME_COLORS["danger"], "alert", "#FEF2F2")
        for c in (self.card_pid, self.card_obs, self.card_avail, self.card_sepsis):
            c.setMinimumHeight(88)
            kpi_row.addWidget(c)
        right_layout.addLayout(kpi_row)

        # Spreadsheet search + column + export toolbar
        tbl_bar = QFrame()
        tbl_bar.setObjectName("Card")
        apply_card_shadow(tbl_bar)
        tbl_bar_layout = QHBoxLayout(tbl_bar)
        tbl_bar_layout.setContentsMargins(10, 8, 10, 8)
        tbl_bar_layout.setSpacing(8)

        self.var_search_edit = QLineEdit()
        self.var_search_edit.setPlaceholderText("Filter clinical variable columns (e.g. HR, MAP, Lactate)...")
        self.var_search_edit.textChanged.connect(self._apply_table_filters)
        tbl_bar_layout.addWidget(self.var_search_edit)

        self.general_search_edit = QLineEdit()
        self.general_search_edit.setPlaceholderText("Search table rows (value / hour / SepsisLabel)...")
        self.general_search_edit.textChanged.connect(self._apply_table_filters)
        tbl_bar_layout.addWidget(self.general_search_edit)

        self.highlight_miss_cb = QCheckBox("Highlight Missing")
        self.highlight_miss_cb.setChecked(True)
        self.highlight_miss_cb.toggled.connect(self._on_toggle_missing_highlight)
        tbl_bar_layout.addWidget(self.highlight_miss_cb)

        self.cols_btn = QPushButton("Columns...")
        self.cols_btn.clicked.connect(self._on_choose_columns)
        tbl_bar_layout.addWidget(self.cols_btn)

        right_layout.addWidget(tbl_bar)

        # Main Hourly Table
        self.data_model = PandasTableModel(highlight_missing=True, highlight_sepsis=True)
        self.data_table = DataTableView()
        self.data_table.setModel(self.data_model)
        right_layout.addWidget(self.data_table, 1)

        # Bottom Export Action Bar
        exp_bar = QHBoxLayout()
        self.table_info_lbl = QLabel("Select a patient on the left to inspect hourly records.")
        self.table_info_lbl.setStyleSheet(f"color: {THEME_COLORS['text_secondary']};")
        exp_bar.addWidget(self.table_info_lbl)
        exp_bar.addStretch()

        self.exp_pat_csv_btn = QPushButton("Export Patient CSV")
        self.exp_pat_csv_btn.clicked.connect(self._on_export_patient_csv)
        self.exp_pat_xlsx_btn = QPushButton("Export Patient Excel")
        self.exp_pat_xlsx_btn.clicked.connect(self._on_export_patient_excel)
        self.exp_filtered_csv_btn = QPushButton("Export Filtered Table CSV")
        self.exp_filtered_csv_btn.clicked.connect(self._on_export_filtered_csv)

        exp_bar.addWidget(self.exp_pat_csv_btn)
        exp_bar.addWidget(self.exp_pat_xlsx_btn)
        exp_bar.addWidget(self.exp_filtered_csv_btn)
        right_layout.addLayout(exp_bar)

        splitter.addWidget(right_panel)
        splitter.setSizes([380, 760])
        root.addWidget(splitter, 1)

    def _on_dataset_changed(self) -> None:
        self._raw_table_df = pd.DataFrame()
        self.refresh_patient_index()

    def refresh_patient_index(self) -> None:
        """Reload filtered patient index and reset to page 0."""
        dataset_name = self.dataset_combo.currentText()
        search_q = self.patient_search_edit.text()
        sep_filter = self.sepsis_filter_combo.currentText()
        try:
            self._filtered_index_df = filter_patient_index(dataset_name, search_q, sep_filter)
        except Exception as exc:  # noqa: BLE001
            self._filtered_index_df = pd.DataFrame()
            self.index_title_lbl.setText(f"Dataset unavailable: {exc}")
            self.index_model.set_dataframe(pd.DataFrame())
            return

        self._current_page = 0
        self._render_index_page()

        # Automatically inspect first patient on initial load if table is empty
        if self._raw_table_df.empty and not self._filtered_index_df.empty:
            first_pid = str(self._filtered_index_df.iloc[0]["patient_id"])
            self._start_load_patient(dataset_name, first_pid)

    def _render_index_page(self) -> None:
        total = len(self._filtered_index_df)
        total_pages = max(1, (total + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self._current_page = min(self._current_page, total_pages - 1)
        start = self._current_page * self.PAGE_SIZE
        end = start + self.PAGE_SIZE

        cols_show = ["patient_id", "observations", "sepsis_positive", "sepsis_pos_obs", "clinical_missing_pct", "age"]
        avail_cols = [c for c in cols_show if c in self._filtered_index_df.columns]
        page_df = self._filtered_index_df.iloc[start:end][avail_cols].reset_index(drop=True)
        self.index_model.set_dataframe(page_df)
        self.index_title_lbl.setText(f"Patients Matched: {total:,} (showing {len(page_df)})")
        self.page_lbl.setText(f"Page {self._current_page + 1} / {total_pages}")
        self.prev_page_btn.setEnabled(self._current_page > 0)
        self.next_page_btn.setEnabled(self._current_page + 1 < total_pages)

    def _prev_page(self) -> None:
        if self._current_page > 0:
            self._current_page -= 1
            self._render_index_page()

    def _next_page(self) -> None:
        total_pages = max(1, (len(self._filtered_index_df) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        if self._current_page + 1 < total_pages:
            self._current_page += 1
            self._render_index_page()

    def _on_index_row_selected(self) -> None:
        sel = self.index_table.selectionModel().selectedRows()
        if not sel:
            return
        row_idx = sel[0].row()
        df_page = self.index_model.dataframe()
        if 0 <= row_idx < len(df_page):
            pid = str(df_page.iloc[row_idx]["patient_id"])
            dataset_name = self.dataset_combo.currentText()
            self._start_load_patient(dataset_name, pid)

    def _on_load_typed_patient(self) -> None:
        pid = self.patient_search_edit.text().strip()
        if not pid:
            if not self._filtered_index_df.empty:
                pid = str(self._filtered_index_df.iloc[0]["patient_id"])
            else:
                QMessageBox.information(self, "Enter Patient ID", "Please enter or select a Patient ID.")
                return
        self._start_load_patient(self.dataset_combo.currentText(), pid)

    def _start_load_patient(self, dataset_name: str, patient_id: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.table_info_lbl.setText(f"Loading {patient_id} from {dataset_name}...")
        self.status_message.emit(f"Loading patient {patient_id}...")

        self._worker = WorkerThread(load_patient_df, dataset_name, patient_id, include_metadata=True)
        self._worker.finished_result.connect(self._on_patient_loaded)
        self._worker.failed.connect(self._on_worker_error)
        self._worker.start()

    def _on_patient_loaded(self, df: pd.DataFrame) -> None:
        self._current_patient_df = df
        self._raw_table_df = df
        summary = get_patient_inspection_summary(df)

        self.card_pid.set_value(summary["patient_id"], summary["dataset"])
        self.card_obs.set_value(f"{summary['total_observations']}", "Hourly observations")
        self.card_avail.set_value(
            f"{summary['available_clinical_variables']} / {summary['total_clinical_variables']}",
            f"Missing cells: {summary['missing_pct']}%",
        )
        sep_txt = f"{summary['sepsis_pos_obs']} pos / {summary['sepsis_neg_obs']} neg"
        self.card_sepsis.set_value(
            "Positive" if summary["sepsis_positive_patient"] else "Non-Sepsis",
            sep_txt,
        )
        self._apply_table_filters()
        self.status_message.emit(f"Loaded {summary['patient_id']} ({summary['total_observations']} hours).")

    def _on_load_batch_preview(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        dataset_name = self.dataset_combo.currentText()
        ids = (
            self._filtered_index_df["patient_id"].astype(str).head(25).tolist()
            if not self._filtered_index_df.empty
            else None
        )
        self.table_info_lbl.setText(f"Loading 25-patient preview from {dataset_name}...")
        self._worker = WorkerThread(load_paginated_dataset_rows, dataset_name, ids, 25)
        self._worker.finished_result.connect(self._on_batch_loaded)
        self._worker.failed.connect(self._on_worker_error)
        self._worker.start()

    def _on_batch_loaded(self, df: pd.DataFrame) -> None:
        self._raw_table_df = df
        self.card_pid.set_value("25 Patients", self.dataset_combo.currentText())
        self.card_obs.set_value(f"{len(df):,}", "Combined preview rows")
        n_sep = int((df["SepsisLabel"] == 1).sum()) if "SepsisLabel" in df.columns else 0
        self.card_sepsis.set_value(f"{n_sep:,} Pos Rows", f"{len(df) - n_sep:,} Neg Rows")
        self._apply_table_filters()
        self.status_message.emit(f"Loaded 25-patient preview ({len(df):,} rows).")

    def _on_worker_error(self, err: str) -> None:
        first_line = err.strip().splitlines()[0]
        self.table_info_lbl.setText(f"Error: {first_line}")
        QMessageBox.warning(self, "Dataset Explorer Error", first_line)

    def _apply_table_filters(self) -> None:
        if self._raw_table_df.empty:
            self.data_model.set_dataframe(pd.DataFrame())
            return

        df = self._raw_table_df
        row_q = self.general_search_edit.text().strip().lower()
        if row_q:
            mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(row_q, na=False)).any(axis=1)
            df = df[mask].reset_index(drop=True)

        var_q = self.var_search_edit.text().strip().lower()
        base_cols = list(df.columns)
        if var_q:
            always = {"PatientID", "Hour", "Dataset", "SepsisLabel"}
            matched = [c for c in base_cols if c in always or var_q in c.lower()]
            visible = matched
        else:
            visible = [c for c in self._visible_columns if c in base_cols]

        self.data_model.set_dataframe(df)
        self.data_table.apply_column_visibility(visible)
        self.table_info_lbl.setText(
            f"Showing {len(df):,} rows × {len(visible)} visible columns (of {len(base_cols)} total)."
        )

    def _on_toggle_missing_highlight(self, checked: bool) -> None:
        self.data_model.set_highlight_missing(checked)

    def _on_choose_columns(self) -> None:
        if self._raw_table_df.empty:
            all_cols = ["PatientID", "Hour", "Dataset"] + ALL_COLUMNS
        else:
            all_cols = list(self._raw_table_df.columns)
        dlg = ColumnVisibilityDialog(all_cols, self._visible_columns, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            chosen = dlg.selected_columns()
            if chosen:
                self._visible_columns = chosen
                self._apply_table_filters()

    def _on_export_patient_csv(self) -> None:
        if self._current_patient_df.empty:
            QMessageBox.information(self, "No Patient Selected", "Select or load a patient first.")
            return
        pid = str(self._current_patient_df["PatientID"].iloc[0])
        default_path = str(REPORTS_DIR / f"{pid}.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export Patient CSV", default_path, "CSV Files (*.csv)")
        if path:
            export_dataframe_csv(self._current_patient_df, Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved patient CSV to:\n{path}")

    def _on_export_patient_excel(self) -> None:
        if self._current_patient_df.empty:
            QMessageBox.information(self, "No Patient Selected", "Select or load a patient first.")
            return
        pid = str(self._current_patient_df["PatientID"].iloc[0])
        default_path = str(REPORTS_DIR / f"{pid}.xlsx")
        path, _ = QFileDialog.getSaveFileName(self, "Export Patient Excel", default_path, "Excel Files (*.xlsx)")
        if path:
            export_single_patient_excel(self._current_patient_df, Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved patient Excel workbook to:\n{path}")

    def _on_export_filtered_csv(self) -> None:
        df = self.data_model.dataframe()
        if df.empty:
            QMessageBox.information(self, "Empty Table", "There are no rows in the current table to export.")
            return
        default_path = str(REPORTS_DIR / "filtered_dataset_table.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export Filtered Table CSV", default_path, "CSV Files (*.csv)")
        if path:
            export_dataframe_csv(df, Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved {len(df):,} rows to:\n{path}")

    def _on_export_summary(self) -> None:
        default_path = str(REPORTS_DIR / "estra_dataset_summary_export.xlsx")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Dataset Summary Report",
            default_path,
            "Excel Files (*.xlsx);;CSV Files (*.csv)",
        )
        if path:
            ov = get_dashboard_overview()
            export_dataset_summary_report(ov, Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved dataset summary report to:\n{path}")
