"""Dark-themed Matplotlib chart canvas widget for PyQt6."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QFrame, QSizePolicy, QVBoxLayout

from config import THEME_COLORS


class ChartWidget(QFrame):
    """Embedded Matplotlib canvas styled to match the ESTra dark navy theme."""

    def __init__(self, figsize: tuple[float, float] = (6.0, 3.8), parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.figure = Figure(figsize=figsize, dpi=100, facecolor=THEME_COLORS["bg_card"])
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.canvas)

    def clear_and_get_axes(self, nrows: int = 1, ncols: int = 1):
        """Clear figure and return styled dark-theme axes."""
        self.figure.clear()
        axes = self.figure.subplots(nrows, ncols)
        if nrows == 1 and ncols == 1:
            self.style_axes(axes)
        else:
            for ax in axes.ravel():
                self.style_axes(ax)
        return axes

    @staticmethod
    def style_axes(ax) -> None:
        """Apply consistent dark healthcare palette styling to a Matplotlib Axes."""
        ax.set_facecolor("#0F1829")
        ax.tick_params(colors=THEME_COLORS["text_secondary"], labelsize=8.5)
        ax.xaxis.label.set_color(THEME_COLORS["text_secondary"])
        ax.yaxis.label.set_color(THEME_COLORS["text_secondary"])
        ax.title.set_color(THEME_COLORS["text_main"])
        ax.title.set_fontsize(10.5)
        ax.title.set_fontweight("bold")
        for spine in ax.spines.values():
            spine.set_color(THEME_COLORS["border"])
        ax.grid(True, linestyle="--", alpha=0.22, color="#64748B")

    def draw(self, tight: bool = True) -> None:
        """Render updated Matplotlib figure."""
        if tight:
            try:
                self.figure.tight_layout(pad=1.2)
            except Exception:  # noqa: BLE001
                pass
        self.canvas.draw_idle()

    def save_to_file(self, output_path: Path) -> Path:
        """Export current chart figure as PNG."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=self.figure.get_facecolor())
        return output_path
