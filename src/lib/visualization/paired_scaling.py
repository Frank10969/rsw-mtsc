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
    global FIGURE_NOTE
    FIGURE_NOTE = note


def scaling_curve_frame(metric_table: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric not in metric_table.columns:
        metric_table = metric_table.assign(**{metric: float("nan")})
    collisions = metric_table.loc[metric_table.duplicated(subset=["model", "train_size"], keep=False)]
    if len(collisions):
        pairs = sorted({(str(row.model), row.train_size) for row in collisions.itertuples()})
        raise ValueError(f"duplicate (model, train_size) rows: {pairs}")
    return metric_table.pivot(index="train_size", columns="model", values=metric).sort_index()


def probe_cells(metric_table: pd.DataFrame) -> set[tuple[str, int]]:
    if "probe" not in metric_table.columns:
        return set()
    probes = metric_table[metric_table["probe"].astype(bool)]
    return set(zip(probes["model"], probes["train_size"].astype(int)))


def probe_suffix(model: str, train_size: int, probes: Collection[tuple[str, int]]) -> str:
    return PROBE_MARK if (model, int(train_size)) in probes else ""


def footnotes(fig: Figure, below: float) -> list[Text]:
    return [
        text
        for text in fig.texts
        if text.get_verticalalignment() == "top" and text.get_text() and text.get_position()[1] <= below
    ]


def stack_footnotes(fig: Figure, texts: list[Text], top: float) -> None:
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    for text in texts:
        text.set_y(top)
        top = text.get_window_extent(renderer).y0 / fig.bbox.height - NOTE_GAP


def save_and_keep_open(fig: Figure, save_path: str | Path | None) -> Figure:
    fig.tight_layout()
    if FIGURE_NOTE:
        notes = footnotes(fig, below=0.0)
        stamp = fig.text(0.0, FIGURE_NOTE_Y, FIGURE_NOTE, fontsize=6, color="dimgray", va="top")
        if notes:
            stack_footnotes(fig, [*notes, stamp], max(text.get_position()[1] for text in notes))
    if save_path is not None:
        save_figure(fig, save_path)
    return fig
