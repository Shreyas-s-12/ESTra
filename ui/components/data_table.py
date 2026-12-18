"""Pandas-backed QAbstractTableModel and light-theme spreadsheet QTableView."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QTableView

from config import TARGET_COLUMN


class PandasTableModel(QAbstractTableModel):
    """High-performance Qt table model backed by a Pandas DataFrame."""

    # Subtle light-theme cell highlights
    MISSING_BG = QBrush(QColor("#FEF3C7"))  # soft warm amber
    MISSING_FG = QBrush(QColor("#B45309"))
    IMPUTED_BG = QBrush(QColor("#EDE9FE"))  # soft violet for model-imputed cells
    IMPUTED_FG = QBrush(QColor("#5B21B6"))
    SEPSIS_BG = QBrush(QColor("#FEE2E2"))   # soft rose highlight
    NUM_FG = QBrush(QColor("#1E293B"))

    def __init__(
        self,
        df: Optional[pd.DataFrame] = None,
        highlight_missing: bool = True,
        highlight_sepsis: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._df = df.copy() if df is not None else pd.DataFrame()
        self.highlight_missing = highlight_missing
        self.highlight_sepsis = highlight_sepsis
        self._imputed_lookup: Optional[Dict[Tuple[int, str], bool]] = None
        self._hour_col_idx = self._find_hour_col()
        self._sepsis_col_idx = self._find_sepsis_col()

    def _find_hour_col(self) -> Optional[int]:
        for name in ("Hour", "ICU Hour"):
            if name in self._df.columns:
                return list(self._df.columns).index(name)
        return None

    def _find_sepsis_col(self) -> Optional[int]:
        for name in (TARGET_COLUMN, "sepsis_positive", "ActualSepsisLabel", "PredictedClass"):
            if name in self._df.columns:
                return list(self._df.columns).index(name)
        return None

    def set_dataframe(self, df: pd.DataFrame) -> None:
        """Replace backing DataFrame safely."""
        self.beginResetModel()
        self._df = df.copy()
        self._hour_col_idx = self._find_hour_col()
        self._sepsis_col_idx = self._find_sepsis_col()
        self.endResetModel()

    def set_imputed_lookup(self, lookup: Optional[Dict[Tuple[int, str], bool]]) -> None:
        """Highlight originally-missing cells that were imputed for model inference."""
        self._imputed_lookup = lookup
        if not self._df.empty:
            top_left = self.index(0, 0)
            bot_right = self.index(self.rowCount() - 1, self.columnCount() - 1)
            self.dataChanged.emit(
                top_left,
                bot_right,
                [Qt.ItemDataRole.BackgroundRole, Qt.ItemDataRole.ForegroundRole, Qt.ItemDataRole.ToolTipRole],
            )

    def _is_cell_imputed(self, row: int, col: int) -> bool:
        if not self._imputed_lookup or self._hour_col_idx is None:
            return False
        hr_val = self._df.iat[row, self._hour_col_idx]
        if pd.isna(hr_val):
            return False
        col_name = str(self._df.columns[col])
        return bool(self._imputed_lookup.get((int(hr_val), col_name), False))

    def set_highlight_missing(self, enabled: bool) -> None:
        self.highlight_missing = enabled
        if not self._df.empty:
            top_left = self.index(0, 0)
            bot_right = self.index(self.rowCount() - 1, self.columnCount() - 1)
            self.dataChanged.emit(
                top_left,
                bot_right,
                [Qt.ItemDataRole.BackgroundRole, Qt.ItemDataRole.ForegroundRole],
            )

    def dataframe(self) -> pd.DataFrame:
        return self._df

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._df)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._df.columns)

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self._df.columns):
                return str(self._df.columns[section])
        else:
            return str(section + 1)
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        row = index.row()
        col = index.column()
        val = self._df.iat[row, col]
        is_na = pd.isna(val)

        if role == Qt.ItemDataRole.DisplayRole:
            if is_na:
                return "NaN"
            if isinstance(val, (float, np.floating)):
                if float(val).is_integer():
                    return f"{int(val)}"
                return f"{val:.4f}".rstrip("0").rstrip(".")
            return str(val)

        if role == Qt.ItemDataRole.TextAlignmentRole:
            if is_na or isinstance(val, (int, float, np.integer, np.floating)):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        if role == Qt.ItemDataRole.BackgroundRole:
            if is_na and self.highlight_missing:
                return self.MISSING_BG
            if self._is_cell_imputed(row, col):
                return self.IMPUTED_BG
            if self.highlight_sepsis and self._sepsis_col_idx is not None:
                sep_val = self._df.iat[row, self._sepsis_col_idx]
                if not pd.isna(sep_val) and float(sep_val) == 1.0:
                    return self.SEPSIS_BG
            return None

        if role == Qt.ItemDataRole.ForegroundRole:
            if is_na and self.highlight_missing:
                return self.MISSING_FG
            if self._is_cell_imputed(row, col):
                return self.IMPUTED_FG
            return self.NUM_FG

        if role == Qt.ItemDataRole.ToolTipRole and self._imputed_lookup is not None:
            if self._is_cell_imputed(row, col):
                return "Imputed value (originally missing at this hour; patient forward-fill or training median applied)"
            col_name = str(self._df.columns[col])
            if self._hour_col_idx is not None and col_name not in ("PatientID", "Hour", TARGET_COLUMN):
                return "Originally observed measurement"

        return None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if self._df.empty or not (0 <= column < len(self._df.columns)):
            return
        col_name = self._df.columns[column]
        ascending = order == Qt.SortOrder.AscendingOrder
        self.layoutAboutToBeChanged.emit()
        self._df = self._df.sort_values(
            by=col_name, ascending=ascending, na_position="last", kind="mergesort"
        ).reset_index(drop=True)
        self.layoutChanged.emit()


class DataTableView(QTableView):
    """Configured spreadsheet-style QTableView with clean borders, sorting, and resizing."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlternatingRowColors(True)
        self.setSortingEnabled(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.horizontalHeader().setStretchLastSection(False)
        self.horizontalHeader().setDefaultSectionSize(124)
        self.verticalHeader().setDefaultSectionSize(28)

    def apply_column_visibility(self, visible_columns: List[str]) -> None:
        """Show only columns present in `visible_columns`."""
        model = self.model()
        if not isinstance(model, PandasTableModel):
            return
        visible_set = set(visible_columns)
        for col_idx, col_name in enumerate(model.dataframe().columns):
            self.setColumnHidden(col_idx, str(col_name) not in visible_set)
