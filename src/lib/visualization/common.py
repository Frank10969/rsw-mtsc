"""Shared matplotlib style and figure saving."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

from lib.constants import DEFAULT_DPI

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
# Keep SVG text editable instead of converting it to paths.
plt.rcParams["svg.fonttype"] = "none"

VECTOR_SUFFIX = ".svg"
PDF_FONTTYPE = 42


def save_figure(fig: Figure, save_path: str | Path) -> None:
    """Save ``fig`` at ``save_path`` and as an SVG copy next to it."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Type 42 embeds TrueType fonts in PDF output.
    with plt.rc_context({"pdf.fonttype": PDF_FONTTYPE}):
        fig.savefig(path, dpi=DEFAULT_DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(VECTOR_SUFFIX), dpi=DEFAULT_DPI, bbox_inches="tight")


def finish_plot(fig: Figure, save_path: str | None = None) -> None:
    """Tighten the layout, then save and close ``fig``, or show it without a path."""
    plt.tight_layout()
    if save_path:
        save_figure(fig, save_path)
        plt.close(fig)
    else:
        plt.show()
