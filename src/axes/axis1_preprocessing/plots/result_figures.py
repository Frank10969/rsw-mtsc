"""Result figures of axis 1, drawn from the exported figure tables."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from axes.axis1_preprocessing.core.pipelines import N_SEED_REPEATS, NORM_LEVELS, TRIM_LEVELS
from lib.visualization import style
from lib.visualization.layout import REFERENCE_WIDTH, bottom_legend, panel_letters, reference_handle

STEM_PRIMARY = "primary_metrics"
STEM_GAP = "generalization_gap"
STEM_CONFUSION = "confusion_matrices"
CSV_SUFFIX = ".csv"

METRICS = ("balanced_accuracy", "f1_macro", "mcc")
POINT_REFERENCE = "baseline_point"

METRIC_COLUMN = "metric"
TRIM_COLUMN = "trim"
NORM_COLUMN = "norm"
MEAN_COLUMN = "mean"
MIN_COLUMN = "min"
MAX_COLUMN = "max"
BASELINE_COLUMN = "baseline"
TRUE_COLUMN = "true_class"
PREDICTED_COLUMN = "predicted_class"
COUNT_COLUMN = "count"
SHARE_COLUMN = "share"
SHARE_MIN_COLUMN = "share_min"
SHARE_MAX_COLUMN = "share_max"

NORM_LABELS = {"none": "none", "global_z": "global", "instance_z": "instance", "point_z": "point"}
NORM_CODES = {"none": "N1", "global_z": "N2", "instance_z": "N3", "point_z": "N4"}
TRIM_LABELS = {"pad": "pad (all phases)", "main": "MAIN window"}
# pad is filled blue, MAIN is hollow and hatched orange.
TRIM_COLORS = {"pad": style.OKABE_ITO_BLUE, "main": style.OKABE_ITO_ORANGE}
MAIN_HATCH = "////"

AXIS_NORM = "Normalization"
AXIS_TRUE = "True class"
AXIS_PREDICTED = "Predicted class"
GAP_LABEL = "Generalization gap"
CUT_MARK = "(truncated)"
LEGEND_SPAN = f"Range of the {N_SEED_REPEATS} seeds"

BAR_WIDTH = 0.36
BAR_EDGE_WIDTH = 0.8
SPAN_COLOR = style.OKABE_ITO_BLACK
SPAN_WIDTH = 1.0
# Caps of the seed range like boxplot whiskers; the legend shows them upright with two points.
SPAN_CAP_MARKER = "_"
SPAN_CAP_PT = 5.0
SPAN_LEGEND_MARKER = "|"
SPAN_LEGEND_POINTS = 2
X_PAD = 0.6
CELL_PAD_FRACTION = 0.15
CELL_FIGURE_HEIGHT_IN = 2.4
VALUE_DECIMALS = style.VALUE_LABEL_DECIMALS
# A baseline further than this many seed ranges from the cells is shown as an edge mark, not a line.
REFERENCE_FAR_SPANS = 1.0
EDGE_MARK_X = 0.98
EDGE_MARK_INSET = 0.02
EDGE_MARK_PT = style.BASE_FONT_PT - 2
EDGE_MARK_BOX_ALPHA = 0.85
EDGE_MARK_BOX_PAD = 1.0
ARROW_UP = "\N{UPWARDS ARROW}"
ARROW_DOWN = "\N{DOWNWARDS ARROW}"

GRID_HEIGHT_IN = 4.3
GRID_SPACING = {"left": 0.14, "right": 0.98, "bottom": 0.27, "top": 0.94, "wspace": 0.08, "hspace": 0.08}
GRID_COLORBAR_FRACTION = 0.03
COLORBAR_PAD = 0.04
# Shared x label below the rotated class names, in figure coordinates.
GRID_XLABEL_Y = 0.08
GRID_HEADER_Y = 1.04
GRID_TICK_ROTATION = 60
SHARE_DECIMALS = 1
# Rounding before floor and ceil removes float residue such as 30.000000000000004.
SPAN_GUARD_DECIMALS = 6
PERCENT = 100
EN_DASH = "\N{EN DASH}"


def read_table(data_dir: Path, stem: str) -> pd.DataFrame:
    """Return the figure table ``<stem>.csv`` from ``data_dir``."""
    return pd.read_csv(Path(data_dir) / f"{stem}{CSV_SUFFIX}")


def reference_is_far(low: float, high: float, reference: float) -> bool:
    """Return whether ``reference`` lies more than ``REFERENCE_FAR_SPANS`` ranges outside [low, high]."""
    distance = max(low - reference, reference - high, 0.0)
    return distance > REFERENCE_FAR_SPANS * (high - low)


def draw_bars(ax: Axes, panel: pd.DataFrame) -> None:
    """Draw pad and MAIN bars around each normalization tick with the seed range."""
    for trim, offset in zip(TRIM_LEVELS, (-BAR_WIDTH / 2, BAR_WIDTH / 2), strict=True):
        color = TRIM_COLORS[trim]
        for position, norm in enumerate(NORM_LEVELS):
            cell = panel[(panel[TRIM_COLUMN] == trim) & (panel[NORM_COLUMN] == norm)].iloc[0]
            x = position + offset
            ax.bar(
                x,
                cell[MEAN_COLUMN],
                width=BAR_WIDTH,
                color=color if trim == "pad" else "white",
                edgecolor=color,
                hatch=None if trim == "pad" else MAIN_HATCH,
                linewidth=BAR_EDGE_WIDTH,
            )
            ax.plot(
                [x, x],
                [cell[MIN_COLUMN], cell[MAX_COLUMN]],
                color=SPAN_COLOR,
                linewidth=SPAN_WIDTH,
                marker=SPAN_CAP_MARKER,
                markersize=SPAN_CAP_PT,
                markeredgewidth=SPAN_WIDTH,
            )


def edge_mark(ax: Axes, value: float, above: bool) -> None:
    """Write a far baseline with its value and direction in the top right corner."""
    arrow = ARROW_UP if above else ARROW_DOWN
    ax.text(
        EDGE_MARK_X,
        1.0 - EDGE_MARK_INSET,
        f"{style.REFERENCE_LABELS[POINT_REFERENCE]}\n{style.format_number(value, VALUE_DECIMALS)} {arrow}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=EDGE_MARK_PT,
        color=style.REFERENCE_COLOR,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": EDGE_MARK_BOX_ALPHA, "pad": EDGE_MARK_BOX_PAD},
    )


def trim_handles() -> list[Line2D | Patch]:
    """Return the legend entries of pad, MAIN and the seed range."""
    return [
        Patch(facecolor=TRIM_COLORS["pad"], edgecolor=TRIM_COLORS["pad"], label=TRIM_LABELS["pad"]),
        Patch(facecolor="white", edgecolor=TRIM_COLORS["main"], hatch=MAIN_HATCH, label=TRIM_LABELS["main"]),
        Line2D(
            [],
            [],
            color=SPAN_COLOR,
            linewidth=SPAN_WIDTH,
            marker=SPAN_LEGEND_MARKER,
            markersize=SPAN_CAP_PT,
            markeredgewidth=SPAN_WIDTH,
            label=LEGEND_SPAN,
        ),
    ]


def draw_cell_panels(table: pd.DataFrame, ylabels: Sequence[str]) -> Figure:
    """Draw one bar panel per metric with normalization on x and a truncated y axis.

    Parameters
    ----------
    table : DataFrame
        One row per metric, trim and normalization with columns ``mean``, ``min`` and ``max`` over the
        seeds, optionally ``baseline`` per metric.
    ylabels : sequence of str
        y label per metric in ``METRICS`` order.

    Returns
    -------
    Figure
        Figure with a legend below the panels.
    """
    with style.context():
        fig, axes = plt.subplots(
            1, len(METRICS), figsize=(style.DOUBLE_COLUMN_WIDTH_IN, CELL_FIGURE_HEIGHT_IN), squeeze=False
        )
        panels = list(axes[0])
        has_line = False
        for ax, metric, ylabel in zip(panels, METRICS, ylabels, strict=True):
            panel = table[table[METRIC_COLUMN] == metric]
            draw_bars(ax, panel)
            low, high = float(panel[MIN_COLUMN].min()), float(panel[MAX_COLUMN].max())
            values = [low, high]
            if BASELINE_COLUMN in panel:
                reference = float(panel[BASELINE_COLUMN].iloc[0])
                # A far baseline would stretch the axis until the seed ranges merge, so it does not set the limits.
                if reference_is_far(low, high, reference):
                    edge_mark(ax, reference, above=reference > high)
                else:
                    ax.axhline(
                        reference,
                        color=style.REFERENCE_COLOR,
                        linestyle=style.REFERENCE_LINESTYLES[POINT_REFERENCE],
                        linewidth=REFERENCE_WIDTH,
                    )
                    values.append(reference)
                    has_line = True
            bottom, top = style.tight_ylim(values, pad_fraction=CELL_PAD_FRACTION)
            bottom = max(bottom, 0.0)
            ax.set_ylim(bottom, top)
            ax.set_ylabel(f"{ylabel}\n{CUT_MARK}" if bottom > 0 else ylabel)
            ax.set_xticks(range(len(NORM_LEVELS)))
            ax.set_xticklabels([f"{NORM_LABELS[norm]}\n{NORM_CODES[norm]}" for norm in NORM_LEVELS])
            ax.set_xlim(-X_PAD, len(NORM_LEVELS) - 1 + X_PAD)
            ax.set_xlabel(AXIS_NORM)
            ax.grid(axis="x", visible=False)
        panel_letters(panels)
        fig.tight_layout()
        handles = trim_handles()
        if has_line:
            handles.append(reference_handle(POINT_REFERENCE))
        bottom_legend(fig, handles, ncol=len(handles), numpoints=SPAN_LEGEND_POINTS)
    return fig


def draw_primary_metrics(table: pd.DataFrame) -> Figure:
    """Draw test Balanced Accuracy, F1-macro and MCC per cell against the point baseline."""
    return draw_cell_panels(table, [style.METRIC_LABELS[metric] for metric in METRICS])


def draw_generalization_gap(table: pd.DataFrame) -> Figure:
    """Draw the train minus test gap of the primary metrics per cell."""
    return draw_cell_panels(table, [f"{GAP_LABEL}\n{style.METRIC_LABELS[metric]}" for metric in METRICS])


def seed_span_text(low: float, high: float) -> str:
    """Return a share range in whole percent with an en dash, rounded outwards."""
    lower = math.floor(round(low * PERCENT, SPAN_GUARD_DECIMALS))
    upper = math.ceil(round(high * PERCENT, SPAN_GUARD_DECIMALS))
    return f"{lower}{EN_DASH}{upper}"


def confusion_panel(ax: Axes, cell: pd.DataFrame, classes: Sequence[str]) -> AxesImage:
    """Draw one row-normalized matrix with the seed range of the recall on the diagonal."""
    n_classes = len(classes)

    def matrix(column: str) -> np.ndarray:
        return cell[column].to_numpy(dtype=float).reshape(n_classes, n_classes)

    shares, low, high = matrix(SHARE_COLUMN), matrix(SHARE_MIN_COLUMN), matrix(SHARE_MAX_COLUMN)
    image = ax.imshow(shares, cmap="Blues", vmin=0.0, vmax=1.0)
    for (i, j), share in np.ndenumerate(shares):
        text = f"{style.format_number(share * PERCENT, SHARE_DECIMALS)} %"
        if i == j:
            text += f"\n{seed_span_text(low[i, i], high[i, i])}"
        color = style.text_color(image.get_cmap()(share))
        ax.text(j, i, text, ha="center", va="center", fontsize=style.LABEL_PT, color=color)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def draw_confusion_matrices(table: pd.DataFrame) -> Figure:
    """Draw the test confusion matrices of all eight cells, summed over the seeds.

    Parameters
    ----------
    table : DataFrame
        One row per trim, normalization, true and predicted class, rows in class order, with columns
        ``share`` (row share of the seed sum), ``share_min`` and ``share_max`` (over single seeds).

    Returns
    -------
    Figure
        Rows pad and MAIN, columns the normalizations, one shared colorbar.
    """
    classes = list(dict.fromkeys(table[TRUE_COLUMN]))
    with style.context():
        fig = plt.figure(figsize=(style.DOUBLE_COLUMN_WIDTH_IN, GRID_HEIGHT_IN))
        grid = fig.add_gridspec(len(TRIM_LEVELS), len(NORM_LEVELS), **GRID_SPACING)
        panels: list[Axes] = []
        image = None
        for row, trim in enumerate(TRIM_LEVELS):
            for column, norm in enumerate(NORM_LEVELS):
                ax = fig.add_subplot(grid[row, column])
                panels.append(ax)
                cell = table[(table[TRIM_COLUMN] == trim) & (table[NORM_COLUMN] == norm)]
                image = confusion_panel(ax, cell, classes)
                ax.set_xticks(range(len(classes)))
                ax.set_yticks(range(len(classes)))
                bottom, left = row == len(TRIM_LEVELS) - 1, column == 0
                ax.set_xticklabels(classes if bottom else [], rotation=GRID_TICK_ROTATION, ha="right")
                ax.set_yticklabels(classes if left else [])
                ax.tick_params(length=0)
                if left:
                    ax.set_ylabel(f"{TRIM_LABELS[trim]}\n{AXIS_TRUE}")
                if row == 0:
                    # Two lines: on one line the English header is wider than the panel.
                    ax.text(
                        0.5,
                        GRID_HEADER_Y,
                        f"{AXIS_NORM}:\n{NORM_LABELS[norm]} ({NORM_CODES[norm]})",
                        transform=ax.transAxes,
                        ha="center",
                        va="bottom",
                        fontweight="bold",
                    )
        fig.colorbar(image, ax=panels, fraction=GRID_COLORBAR_FRACTION, pad=COLORBAR_PAD)
        center = (panels[0].get_position().x0 + panels[-1].get_position().x1) / 2
        fig.supxlabel(AXIS_PREDICTED, x=center, y=GRID_XLABEL_Y, va="bottom", fontsize=style.BASE_FONT_PT)
    return fig


FIGURES = {
    STEM_PRIMARY: draw_primary_metrics,
    STEM_GAP: draw_generalization_gap,
    STEM_CONFUSION: draw_confusion_matrices,
}
