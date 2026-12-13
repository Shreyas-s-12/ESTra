"""Clean white-canvas Matplotlib chart widget for PyQt6 light theme."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QFrame, QSizePolicy, QVBoxLayout

from config import THEME_COLORS
from ui.styles import apply_card_shadow


class ChartWidget(QFrame):
    """White card container hosting a clean white Matplotlib figure."""

    def __init__(self, figsize: tuple[float, float] = (6.0, 3.8), parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        apply_card_shadow(self)

        self.figure = Figure(figsize=figsize, dpi=100, facecolor="#FFFFFF")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self.canvas)

    def clear_and_get_axes(self, nrows: int = 1, ncols: int = 1):
        """Clear figure and return styled white-theme axes."""
        self.figure.clear()
        self.figure.set_facecolor("#FFFFFF")
        axes = self.figure.subplots(nrows, ncols)
        if nrows == 1 and ncols == 1:
            self.style_axes(axes)
        else:
            for ax in axes.ravel():
                self.style_axes(ax)
        return axes

    @staticmethod
    def style_axes(ax) -> None:
        """Apply crisp light-healthcare palette styling to a Matplotlib Axes."""
        ax.set_facecolor("#FFFFFF")
        ax.tick_params(colors=THEME_COLORS["text_secondary"], labelsize=8.5)
        ax.xaxis.label.set_color(THEME_COLORS["text_secondary"])
        ax.yaxis.label.set_color(THEME_COLORS["text_secondary"])
        ax.xaxis.label.set_fontsize(9.0)
        ax.yaxis.label.set_fontsize(9.0)
        ax.title.set_color(THEME_COLORS["text_main"])
        ax.title.set_fontsize(10.5)
        ax.title.set_fontweight("bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(THEME_COLORS["border"])
        ax.spines["bottom"].set_color(THEME_COLORS["border"])
        ax.grid(True, linestyle="--", alpha=0.6, color="#E2E8F0")

    @staticmethod
    def style_legend(ax, loc: str = "best", fontsize: float = 8.5) -> None:
        """Apply consistent white legend styling."""
        leg = ax.legend(
            loc=loc,
            facecolor="#FFFFFF",
            edgecolor=THEME_COLORS["border"],
            labelcolor=THEME_COLORS["text_main"],
            fontsize=fontsize,
            framealpha=0.95,
        )
        if leg is not None:
            leg.get_frame().set_linewidth(0.8)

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
        self.figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
        return output_path
