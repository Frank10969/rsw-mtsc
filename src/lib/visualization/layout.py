"""Panel letters, legends, heatmap panels and PNG export of result figures."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray

from lib.constants import DEFAULT_DPI
from lib.logging_setup import get_logger
from lib.visualization import style

logger = get_logger(__name__)

PNG_SUFFIX = ".png"
CSV_SUFFIX = ".csv"
PANEL_LETTERS = "abcdef"
PANEL_LABEL_Y = 1.02
LEGEND_OFFSET = -0.02
REFERENCE_WIDTH = 0.9

HEATMAP_CMAP = "Blues"
MISSING_COLOR = "#d9d9d9"
SMALL_PT = style.BASE_FONT_PT - 2
RAW_CELL_PT = style.BASE_FONT_PT - 2
EFFECTIVE_CELL_PT = RAW_CELL_PT + 1
# Vertical offset of the two text lines in a cell, in cell units.
CELL_LINE_OFFSET = 0.2
ROW_HEIGHT_IN = 0.24
FIGURE_BASE_HEIGHT_IN = 1.1
COLORBAR_FRACTION = 0.03
COLORBAR_PAD = 0.02


def panel_letters(axes: Sequence[Axes], suffixes: Sequence[str] | None = None) -> None:
    """Write bold ``(a)``, ``(b)``, ... above the top left corner of each panel.

    Parameters
    ----------
    axes : sequence of Axes
        Panels in reading order.
    suffixes : sequence of str, default=None
        Text after each letter, one per panel. None writes the letter only.
    """
    for index, ax in enumerate(axes):
        suffix = f" {suffixes[index]}" if suffixes else ""
        ax.text(
            0.0,
            PANEL_LABEL_Y,
            f"({PANEL_LETTERS[index]}){suffix}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
        )


def reference_handle(key: str, label: str | None = None) -> Line2D:
    """Return the legend entry of a baseline: grey in its line style.

    Parameters
    ----------
    key : {"baseline_majority", "baseline_point"}
        Baseline key in ``REFERENCE_LINESTYLES``.
    label : str, default=None
        Legend text. None uses ``REFERENCE_LABELS[key]``.

    Returns
    -------
    Line2D
        Handle without data.
    """
    return Line2D(
        [],
        [],
        color=style.REFERENCE_COLOR,
        linestyle=style.REFERENCE_LINESTYLES[key],
        linewidth=REFERENCE_WIDTH,
        label=style.REFERENCE_LABELS[key] if label is None else label,
    )


def reference_handles() -> list[Line2D]:
    """Return the legend entries of all baselines."""
    return [reference_handle(key) for key in style.REFERENCE_LABELS]


def note_handle(text: str) -> Line2D:
    """Return a legend entry without a mark, used as a footnote."""
    return Line2D([], [], linestyle="none", label=text)


def bottom_legend(fig: Figure, handles: Sequence[Line2D | Patch], ncol: int = 2, **legend_kwargs: Any) -> None:
    """Place a legend below the figure, with fewer columns if it would be wider.

    Parameters
    ----------
    fig : Figure
        Figure to annotate.
    handles : sequence of Line2D or Patch
        Legend entries.
    ncol : int, default=2
        Maximum number of columns.
    **legend_kwargs
        Passed to ``fig.legend``, for example ``numpoints``.
    """
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    for columns in range(min(ncol, len(handles)), 0, -1):
        legend = fig.legend(
            handles=list(handles),
            loc="upper center",
            bbox_to_anchor=(style.CENTER, LEGEND_OFFSET),
            ncol=columns,
            **legend_kwargs,
        )
        extent = legend.get_window_extent(renderer)
        if columns == 1 or (extent.x0 >= 0 and extent.x1 <= fig.bbox.width):
            return
        legend.remove()


def save(fig: Figure, out_dir: Path, stem: str, dpi: int = DEFAULT_DPI) -> Path:
    """Write ``fig`` as a tightly cropped PNG, close it and return the path.

    Parameters
    ----------
    fig : Figure
        Figure to write.
    out_dir : Path
        Output directory, created if missing.
    stem : str
        File name without suffix.
    dpi : int, default=DEFAULT_DPI
        Raster resolution.

    Returns
    -------
    Path
        Path of the PNG.
    """
    path = Path(out_dir) / f"{stem}{PNG_SUFFIX}"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure written: %s", path)
    return path


def read_table(data_dir: Path, stem: str) -> pd.DataFrame:
    """Return the figure table ``<stem>.csv`` from ``data_dir``."""
    return pd.read_csv(Path(data_dir) / f"{stem}{CSV_SUFFIX}")


def write_table(table: pd.DataFrame, out_dir: Path, stem: str) -> Path:
    """Write ``table`` as ``<stem>.csv`` into ``out_dir`` and return the path."""
    path = Path(out_dir) / f"{stem}{CSV_SUFFIX}"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    logger.info("Table written: %s", path)
    return path


def row_height(n_rows: int) -> float:
    """Return the figure height in inches for ``n_rows`` heatmap rows."""
    return FIGURE_BASE_HEIGHT_IN + ROW_HEIGHT_IN * n_rows


def shared_colorbar(fig: Figure, image: ScalarMappable, axes: Sequence[Axes], label: str) -> None:
    """Draw one labelled colorbar for all ``axes``."""
    colorbar = fig.colorbar(image, ax=list(axes), fraction=COLORBAR_FRACTION, pad=COLORBAR_PAD)
    colorbar.set_label(label)


def footnote_below(fig: Figure, axes: Sequence[Axes], handles: Sequence[Line2D]) -> None:
    """Place footnote entries below the lowest tick label of ``axes``.

    Parameters
    ----------
    fig : Figure
        Figure to annotate.
    axes : sequence of Axes
        Panels whose lowest extent sets the position.
    handles : sequence of Line2D
        Footnote entries, one per line.
    """
    # Rotated tick labels reach far below the axes, so the position needs a drawn figure.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    bottom = min(bbox.y0 for ax in axes if (bbox := ax.get_tightbbox(renderer)) is not None)
    y = fig.transFigure.inverted().transform((0.0, bottom))[1]
    fig.legend(handles=list(handles), loc="upper center", bbox_to_anchor=(style.CENTER, y + LEGEND_OFFSET), ncol=1)


def heatmap_panel(
    ax: Axes,
    values: NDArray[Any],
    texts: list[list[str]],
    rows: list[str],
    columns: list[str],
    missing: dict[int, str],
    raw_texts: list[list[str]] | None = None,
) -> AxesImage:
    """Draw a heatmap on a fixed 0 to 1 scale with the value text in each cell.

    Parameters
    ----------
    ax : Axes
        Target axes.
    values : ndarray of shape (n_rows, n_columns)
        Cell values in [0, 1]. NaN cells are drawn in ``MISSING_COLOR``.
    texts : list of list of str
        Main text per cell, same shape as ``values``.
    rows : list of str
        Row tick labels.
    columns : list of str
        Column tick labels.
    missing : dict of int to str
        Row index to status text, written in italics across the row.
    raw_texts : list of list of str, default=None
        Second, smaller line per cell below the main text. Empty strings keep a cell on one line. None
        draws one line per cell in ``SMALL_PT``.

    Returns
    -------
    AxesImage
        Image for a colorbar.
    """
    cmap = plt.get_cmap(HEATMAP_CMAP).copy()
    cmap.set_bad(MISSING_COLOR)
    # imshow masks NaN cells itself, set_bad colours them.
    image = ax.imshow(values, cmap=cmap, vmin=style.SHARE_VMIN, vmax=style.SHARE_VMAX, aspect="auto")
    for (i, j), text in np.ndenumerate(np.asarray(texts, dtype=object)):
        color = style.text_color(cmap(values[i, j])) if np.isfinite(values[i, j]) else "black"
        raw = raw_texts[i][j] if raw_texts else ""
        offset = CELL_LINE_OFFSET if raw else 0.0
        size = EFFECTIVE_CELL_PT if raw_texts else SMALL_PT
        ax.text(j, i - offset, text, ha="center", va="center", fontsize=size, color=color)
        if raw:
            ax.text(j, i + offset, raw, ha="center", va="center", fontsize=RAW_CELL_PT, color=color)
    for i, text in missing.items():
        ax.text((len(columns) - 1) / 2, i, text, ha="center", va="center", fontsize=SMALL_PT, style="italic")
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image
