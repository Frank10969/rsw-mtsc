"""Scaling curve figure helpers: pivot tables, probe marks, footnotes."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text

from lib.visualization.common import save_figure

FIGURE_NOTE = ""
FIGURE_NOTE_Y = -0.02
NOTE_GAP = 0.01
PROBE_MARK = "*"


def set_figure_note(note: str) -> None:
    """Set the note printed below figures saved by ``save_and_keep_open``."""
    global FIGURE_NOTE
    FIGURE_NOTE = note


def scaling_curve_frame(metric_table: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Pivot one metric to a table of train sizes (rows) by models (columns).

    Parameters
    ----------
    metric_table : DataFrame
        Long table with ``model`` and ``train_size`` columns.
    metric : str
        Column to pivot. A missing column yields NaN values.

    Returns
    -------
    DataFrame
        Sorted by train size.

    Raises
    ------
    ValueError
        If a (model, train_size) pair occurs more than once.
    """
    if metric not in metric_table.columns:
        metric_table = metric_table.assign(**{metric: float("nan")})
    collisions = metric_table.loc[metric_table.duplicated(subset=["model", "train_size"], keep=False)]
    if len(collisions):
        pairs = sorted({(str(row.model), row.train_size) for row in collisions.itertuples()})
        raise ValueError(f"duplicate (model, train_size) rows: {pairs}")
    return metric_table.pivot(index="train_size", columns="model", values=metric).sort_index()


def probe_cells(metric_table: pd.DataFrame) -> set[tuple[str, int]]:
    """Return the (model, train_size) pairs flagged in the ``probe`` column."""
    if "probe" not in metric_table.columns:
        return set()
    probes = metric_table[metric_table["probe"].astype(bool)]
    return set(zip(probes["model"], probes["train_size"].astype(int)))


def probe_suffix(model: str, train_size: int, probes: Collection[tuple[str, int]]) -> str:
    """Return ``PROBE_MARK`` if the cell is a probe, else an empty string."""
    return PROBE_MARK if (model, int(train_size)) in probes else ""


def footnotes(fig: Figure, below: float) -> list[Text]:
    """Return non-empty top-aligned figure texts at or below y position ``below``."""
    return [
        text
        for text in fig.texts
        if text.get_verticalalignment() == "top" and text.get_text() and text.get_position()[1] <= below
    ]


def stack_footnotes(fig: Figure, texts: list[Text], top: float) -> None:
    """Place ``texts`` one below another, starting at figure y position ``top``."""
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    for text in texts:
        text.set_y(top)
        top = text.get_window_extent(renderer).y0 / fig.bbox.height - NOTE_GAP


def save_and_keep_open(fig: Figure, save_path: str | Path | None) -> Figure:
    """Lay out ``fig``, add the figure note, save if a path is given, return it.

    Footnotes already placed below the axes are restacked together with the note.
    """
    fig.tight_layout()
    if FIGURE_NOTE:
        notes = footnotes(fig, below=0.0)
        stamp = fig.text(0.0, FIGURE_NOTE_Y, FIGURE_NOTE, fontsize=6, color="dimgray", va="top")
        if notes:
            stack_footnotes(fig, [*notes, stamp], max(text.get_position()[1] for text in notes))
    if save_path is not None:
        save_figure(fig, save_path)
    return fig
