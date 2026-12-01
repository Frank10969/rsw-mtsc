"""Shared matplotlib style and figure saving."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

from lib.constants import DEFAULT_DPI

# Keep SVG text editable instead of converting it to paths.
plt.rcParams["svg.fonttype"] = "none"

VECTOR_SUFFIX = ".svg"
PDF_FONTTYPE = 42


@contextmanager
def whitegrid_style() -> Iterator[None]:
    """Apply the seaborn whitegrid style and husl palette locally."""
    with plt.style.context("seaborn-v0_8-whitegrid"), sns.color_palette("husl"):
        yield


def save_figure(fig: Figure, save_path: str | Path) -> None:
    """Save ``fig`` at ``save_path`` and as an SVG copy next to it."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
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
