"""Result figures of axis 2, drawn from the figure tables."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from axes.axis2_architecture_scaling.core.cell_layout import MODEL_COLUMN as MODEL_COLUMN
from axes.axis2_architecture_scaling.core.cell_layout import PROBE_COLUMN as PROBE_COLUMN
from axes.axis2_architecture_scaling.core.cell_layout import SIZE_COLUMN as SIZE_COLUMN
from axes.axis2_architecture_scaling.core.cell_layout import STATUS_COLUMN as STATUS_COLUMN
from axes.axis2_architecture_scaling.core.model_groups import BASELINE_MODELS
from axes.axis2_architecture_scaling.core.prior_correction import PRIOR_LINE_ORDER, PRIOR_MATRIX_STEM
from axes.axis2_architecture_scaling.core.summary_table import STATUS_OK as STATUS_OK
from axes.axis2_architecture_scaling.core.tabpfn_subsets import (
    MAIN_FIGURE_SUBSETS,
    SUBSET_ALL,
    SUBSET_CATCH22_ONLY,
    SUBSET_METADATA_ONLY,
    SUBSETS_STEM,
)
from lib.constants import MAJORITY_ESTIMATOR, POINT_ESTIMATOR
from lib.splits.axis2.subsample_creation import TRAIN_SIZES
from lib.visualization import layout, style

CORRECTED_COLUMN = "corrected"
METRIC_COLUMN = "metric"
CLASS_COLUMN = "quality_class"
RECALL_EFFECTIVE_COLUMN = "recall_effective"
RECALL_RAW_COLUMN = "recall_raw"
SUPPORT_COLUMN = "support"
TRAIN_COLUMN = "train"
TEST_RAW_COLUMN = "test_raw"
TEST_EFFECTIVE_COLUMN = "test_effective"
LINE_COLUMN = "line"
SUBSET_COLUMN = "subset"
BALANCED_ACCURACY_COLUMN = "balanced_accuracy"

STEM_TRAINING_SIZE = "a2_training_size_metrics"
STEM_CLASS_RECALL = "a2_class_recall"
STEM_TRAIN_TEST = "a2_generalization_train_test"
STEM_PRIOR_MATRIX = PRIOR_MATRIX_STEM
STEM_TABPFN_SUBSETS = SUBSETS_STEM

SIZES = TRAIN_SIZES
LARGEST = SIZES[-1]
METRICS = ("balanced_accuracy", "f1_macro", "mcc")
CRITICAL_ERROR = "Critical Error"
CLASSES = ("OK", "Surface Defect", "Burnt Spot", CRITICAL_ERROR)
ARCHITECTURES = ("minirocket", "quant", "litemv", "fcnn", "tabpfn_icl", "hybrid")
REFERENCES = BASELINE_MODELS

STATUS_OOM = "oom"
STATUS_TIMEOUT = "timeout"
STATUS_LABELS = {STATUS_OOM: "OOM error", STATUS_TIMEOUT: "Time limit"}
PROBE_MARK = "*"

REFERENCE_NAMES = {"baseline_majority": "Majority class", "baseline_point": "Majority class per weld point"}
RECALL_REFERENCE_NAMES = {
    "baseline_majority": "Majority class\nclassifier",
    "baseline_point": "Per-weld-point\nmajority classifier",
}

# training-size figure with wide panels
# end values in one column right of the largest size
WIDE_WIDTH_IN = 11.4
WIDE_HEIGHT_IN = 3.9
WIDE_LEGEND_COLUMNS = 4
# Arial has no subscript digits for the log axis label
# DejaVu Sans fills in
SUBSCRIPT_FONTS = ["Arial", "DejaVu Sans"]
AXIS_TRAINING_SIZE = "Training welds (log\N{SUBSCRIPT ONE}\N{SUBSCRIPT ZERO} axis)"
CURVE_WIDTH = 1.2
CURVE_Y_PAD = 0.02
Y_HEADROOM = 1.15
LOG_X_MARGIN = 2
LABEL_COLUMN_FACTOR = 2.2
LABEL_COLUMN_ROOM = 9
LABEL_MIN_GAP = 0.06  # smallest vertical gap between two end labels, as a fraction of the y range
LEADER_WIDTH = 0.6
LEADER_SHRINK_PT = 2.5
LEADER_STYLE = ":"
LEADER_ZORDER = 1.5  # leaders lie below curves and marks (zorder 2), so none hides a mark of another architecture
REFERENCE_MARKER = "o"
REFERENCE_MARKER_SIZE = 3
VALUE_DECIMALS = 4

# class recall figure
CELL_DECIMALS = 2
HEATMAP_LABEL_ROOM_IN = 0.6
SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
RECALL_XLABEL = "Quality class"
RECALL_COLORBAR = "Recall corrected"
RECALL_RAW_NOTE = "(value in brackets): recall uncorrected"

# train and test figure
# metrics by row, architectures by column
TRAIN_TEST_HEIGHT_IN = 3.9
TRAIN_TEST_DPI = 240
TEXT_PT = 6
COMPARE_TEXT_PT = 6.5
# an explicit family, because a generic one resolves against the rcParams active at save time
TRAIN_TEST_RC = {
    "font.family": ["DejaVu Sans"],
    "font.size": COMPARE_TEXT_PT,
    "axes.titlesize": COMPARE_TEXT_PT,
    "axes.labelsize": COMPARE_TEXT_PT,
    "xtick.labelsize": TEXT_PT,
    "ytick.labelsize": TEXT_PT,
}
TRAIN_TEST_LABELS = {"balanced_accuracy": "Balanced\nAccuracy", "f1_macro": "F1-Macro", "mcc": "MCC"}
SIZE_LABELS = tuple(f"$10^{len(str(size)) - 1}$" for size in SIZES)
EDGE_PAD = 0.025
Y_TICKS = (0.0, 0.5, 1.0)
STATUS_Y = 0.2
TITLE_PAD = 5
GREY = "#666666"
DARK = "#333333"
LINE_WIDTH = 1
TRAIN_MARKER_SIZE = 3
TEST_MARKER_SIZE = 4
TEST_EDGE_WIDTH = 0.7
CORRECTED_MARKER_SIZE = 2.5
CORRECTED_EDGE_WIDTH = 0.4
CORRECTED_LEGEND_MARKER_SIZE = 3
# line style, marker and fill of the train and test series
# widths and sizes stay with panel and legend
TRAIN_STYLE: dict[str, Any] = {"linestyle": ":", "marker": "x"}
TEST_RAW_STYLE: dict[str, Any] = {"linestyle": "-", "marker": "o", "markerfacecolor": "white"}
TEST_EFFECTIVE_STYLE: dict[str, Any] = {"linestyle": "--", "marker": "s"}
PROBE_OFFSET_PT = (-6, 2)
TRAIN_TEST_XLABEL = "Training welds"

PRIOR_MATRIX_HEIGHT_IN = 3.0
PRIOR_Y_PAD_FRACTION = 0.12
PRIOR_Y_UPPER_LIMIT = 1.0
PRIOR_VALUE_DECIMALS = 2
PRIOR_LEGEND_COLUMNS = 2
PRIOR_LINE_STYLES: dict[str, tuple[str, str, str, str]] = {
    "tabpfn_raw": ("TabPFN raw", style.ARCHITECTURE_COLORS["tabpfn_icl"], "o", "-"),
    "tabpfn_prior": ("TabPFN with prior adjustment", style.ARCHITECTURE_COLORS["tabpfn_icl"], "s", ":"),
    "xgb_raw": ("XGBoost unweighted", style.OKABE_ITO_ORANGE, "o", "-"),
    "xgb_balanced": ("XGBoost balanced (training weights)", style.OKABE_ITO_ORANGE, "^", "--"),
    "xgb_prior": ("XGBoost unweighted + prior adjustment", style.OKABE_ITO_ORANGE, "s", ":"),
}

SUBSET_FIGURE_HEIGHT_IN = 3.8
SUBSET_GROUP_STEP = 0.23
SUBSET_BAR_FILL = 0.94
SUBSET_VALUE_DECIMALS = 3
SUBSET_LEGEND_COLUMNS = 2
SUBSET_BAR_ZORDER = 3
CHANCE_BALANCED_ACCURACY = 0.25
CHANCE_DECIMALS = 2
CHANCE_LINE_ZORDER = 2
CHANCE_LINESTYLE = (0, (3, 2))
SUBSET_SERIES: dict[str, tuple[str, str]] = {
    SUBSET_METADATA_ONLY: ("Metadata only", style.OKABE_ITO_BLUE),
    SUBSET_CATCH22_ONLY: ("Catch22 only", style.OKABE_ITO_VERMILLION),
    SUBSET_ALL: ("Metadata and Catch22", style.OKABE_ITO_GREEN),
}


def cell(table: pd.DataFrame, model: str, size: int) -> pd.DataFrame:
    """Return the rows of one cell, empty if the table has none."""
    return table[(table[MODEL_COLUMN] == model) & (table[SIZE_COLUMN] == size)]


def is_ok(rows: pd.DataFrame) -> bool:
    """Return whether the cell has a result."""
    return not rows.empty and rows[STATUS_COLUMN].iloc[0] == STATUS_OK


def status_text(rows: pd.DataFrame) -> str:
    """Return the label of the cell status, empty for a missing cell."""
    status = str(rows[STATUS_COLUMN].iloc[0]) if not rows.empty else ""
    return STATUS_LABELS.get(status, status)


def ok_segments(table: pd.DataFrame, model: str) -> list[list[int]]:
    """Return runs of neighboring sizes with a value; only these are connected.

    A gap splits the line, and a probe cell is never connected because it comes from another run.
    """
    segments: list[list[int]] = [[]]
    for size in SIZES:
        rows = cell(table, model, size)
        if is_ok(rows) and not bool(rows[PROBE_COLUMN].iloc[0]):
            segments[-1].append(size)
        elif segments[-1]:
            segments.append([])
    return [segment for segment in segments if len(segment) > 1]


def spread_labels(values: dict[str, float], min_gap: float) -> dict[str, float]:
    """Return label heights top down, each at least ``min_gap`` below the last."""
    placed: dict[str, float] = {}
    previous = None
    for key in sorted(values, key=lambda key: values[key], reverse=True):
        height = values[key] if previous is None else min(values[key], previous - min_gap)
        placed[key] = height
        previous = height
    return placed


def draw_references(ax: Axes, table: pd.DataFrame, metric: str) -> list[float]:
    """Draw both baselines of a scaling panel and return their values."""
    drawn: list[float] = []
    for key in REFERENCES:
        # only sizes with a finished baseline run
        sizes = [size for size in SIZES if is_ok(cell(table, key, size))]
        values = [float(cell(table, key, size)[metric].iloc[0]) for size in sizes]
        line: dict[str, Any] = {
            "color": style.REFERENCE_COLOR,
            "linestyle": style.REFERENCE_LINESTYLES[key],
            "linewidth": layout.REFERENCE_WIDTH,
        }
        if key == MAJORITY_ESTIMATOR:
            # one level at the largest size stands for all sizes
            ax.axhline(values[-1], **line)
        else:
            ax.plot(sizes, values, marker=REFERENCE_MARKER, markersize=REFERENCE_MARKER_SIZE, **line)
        drawn.extend(values)
    return drawn


def draw_end_labels(ax: Axes, ends: dict[str, tuple[int, float, bool]]) -> None:
    """Write the last value of every architecture in one column at the right.

    Parameters
    ----------
    ax : Axes
        Panel with final y limits, because the smallest label gap is a fraction of the y range.
    ends : dict of str to tuple
        Last size, its value and whether it is a probe run, per architecture.
    """
    low, high = ax.get_ylim()
    placed = spread_labels({model: value for model, (_, value, _) in ends.items()}, LABEL_MIN_GAP * (high - low))
    for model, (size, value, probe) in ends.items():
        # a series that ends early names its last size
        early = f" ({style.format_int(size)})" if size != LARGEST else ""
        ax.annotate(
            f"{style.format_number(value, VALUE_DECIMALS)}{PROBE_MARK if probe else ''}{early}",
            (size, value),
            xytext=(LARGEST * LABEL_COLUMN_FACTOR, placed[model]),
            textcoords="data",
            va="center",
            fontsize=style.LABEL_PT,
            zorder=LEADER_ZORDER,
            arrowprops={
                "arrowstyle": "-",
                "color": style.ARCHITECTURE_COLORS[model],
                "linewidth": LEADER_WIDTH,
                "linestyle": LEADER_STYLE,
                "relpos": (0.0, 0.5),
                "shrinkA": 0.0,
                "shrinkB": LEADER_SHRINK_PT,
            },
        )


def log_size_axis(ax: Axes, sizes: Sequence[int], labels: Sequence[str], right_factor: float) -> None:
    """Put the training sizes on a log x axis with one tick label per size.

    ``right_factor`` scales the largest size to the right limit, so a panel can leave room for end labels.
    """
    ax.set_xscale("log", base=10)
    ax.set_xticks(sizes, labels)
    # log scale brings minor ticks
    # only the sizes get ticks
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(sizes[0] / LOG_X_MARGIN, sizes[-1] * right_factor)


def scaling_panel(ax: Axes, table: pd.DataFrame, metric: str) -> None:
    """Draw ``metric`` per architecture over training size with end labels.

    Lines connect neighboring sizes of the same run. The majority-class baseline is a horizontal line at its
    value for the largest size, the per-weld-point baseline a dashed line with marks. End values stand in one
    column right of the largest size; a series that ends earlier names its last size.
    """
    ends: dict[str, tuple[int, float, bool]] = {}
    lowest, highest = 0.0, 0.0
    for model in ARCHITECTURES:
        for segment in ok_segments(table, model):
            values = [float(cell(table, model, size)[metric].iloc[0]) for size in segment]
            ax.plot(segment, values, color=style.ARCHITECTURE_COLORS[model], linewidth=CURVE_WIDTH)
        for size in SIZES:
            rows = cell(table, model, size)
            if not is_ok(rows):
                continue
            value = float(rows[metric].iloc[0])
            lowest, highest = min(lowest, value), max(highest, value)
            ax.plot(
                [size],
                [value],
                marker=style.ARCHITECTURE_MARKERS[model],
                color=style.ARCHITECTURE_COLORS[model],
                linestyle="none",
            )
            ends[model] = (size, value, bool(rows[PROBE_COLUMN].iloc[0]))
    highest = max([highest, *draw_references(ax, table, metric)])
    log_size_axis(ax, SIZES, [style.format_int(size) for size in SIZES], LABEL_COLUMN_ROOM)
    ax.set_xlabel(AXIS_TRAINING_SIZE)
    ax.set_ylim(lowest - CURVE_Y_PAD, min(highest * Y_HEADROOM, 1.0) + CURVE_Y_PAD)
    draw_end_labels(ax, ends)


def probe_architectures(table: pd.DataFrame) -> list[str]:
    """Return the names of architectures whose largest size is a probe run."""
    names = []
    for model in ARCHITECTURES:
        rows = cell(table, model, LARGEST)
        if not rows.empty and bool(rows[PROBE_COLUMN].iloc[0]):
            names.append(style.ARCHITECTURE_NAMES[model])
    return names


def training_size_notes(table: pd.DataFrame) -> list[str]:
    """Return notes on failed and probe cells at the largest training size."""
    size = style.format_int(LARGEST)
    notes = []
    for model in ARCHITECTURES:
        rows = cell(table, model, LARGEST)
        if not rows.empty and not is_ok(rows):
            notes.append(f"{style.ARCHITECTURE_NAMES[model]} at {size}: {status_text(rows)}")
    for name in probe_architectures(table):
        notes.append(f"{PROBE_MARK} {name} at {size}: additional run without time limit")
    return notes


def training_size_handles(table: pd.DataFrame) -> list[Line2D]:
    """Return the legend entries: architectures, baselines and notes."""
    architectures = [
        Line2D(
            [],
            [],
            marker=style.ARCHITECTURE_MARKERS[model],
            color=style.ARCHITECTURE_COLORS[model],
            label=style.ARCHITECTURE_NAMES[model],
        )
        for model in ARCHITECTURES
    ]
    references = []
    for key in REFERENCES:
        handle = layout.reference_handle(key, label=REFERENCE_NAMES[key])
        # marks on the per-point baseline only
        if key == POINT_ESTIMATOR:
            handle.set_marker(REFERENCE_MARKER)
            handle.set_markersize(REFERENCE_MARKER_SIZE)
        references.append(handle)
    notes = [layout.note_handle(note) for note in training_size_notes(table)]
    return [*architectures, *references, *notes]


def draw_training_size_metrics(table: pd.DataFrame) -> Figure:
    """Draw the three primary metrics over the training size, one panel each.

    Parameters
    ----------
    table : DataFrame
        One row per cell with ``model``, ``train_size``, ``status``, ``probe`` and one column per metric in
        ``METRICS`` (value after post-hoc correction where the model has one).

    Returns
    -------
    Figure
        Panels (a) to (c) with a legend below.
    """
    with style.context(), plt.rc_context({"font.family": SUBSCRIPT_FONTS}):
        fig, axes = plt.subplots(1, len(METRICS), figsize=(WIDE_WIDTH_IN, WIDE_HEIGHT_IN), sharex=True)
        for ax, metric in zip(axes, METRICS, strict=True):
            scaling_panel(ax, table, metric)
            ax.set_ylabel(style.METRIC_LABELS[metric])
        layout.panel_letters(axes)
        # legend after the layout pass
        # tight_layout ignores figure legends
        fig.tight_layout()
        layout.bottom_legend(fig, training_size_handles(table), ncol=WIDE_LEGEND_COLUMNS)
    return fig


def recall_panel(ax: Axes, table: pd.DataFrame, size: int) -> Any:
    """Draw the recall heatmap of one training size and return the image."""
    models = [*ARCHITECTURES, *REFERENCES]
    values = np.full((len(models), len(CLASSES)), np.nan)  # NaN marks cells without a result
    texts = [["" for _ in CLASSES] for _ in models]
    raw_texts = [["" for _ in CLASSES] for _ in models]
    missing: dict[int, str] = {}
    supports: dict[str, int] = {}
    for i, model in enumerate(models):
        rows = cell(table, model, size)
        if not is_ok(rows):
            missing[i] = status_text(rows)
            continue
        for j, name in enumerate(CLASSES):
            row = rows[rows[CLASS_COLUMN] == name].iloc[0]
            values[i, j] = row[RECALL_EFFECTIVE_COLUMN]
            mark = PROBE_MARK if bool(row[PROBE_COLUMN]) else ""
            texts[i][j] = f"{style.format_number(row[RECALL_EFFECTIVE_COLUMN], CELL_DECIMALS)}{mark}"
            # raw recall in brackets only where a correction applies
            if bool(row[CORRECTED_COLUMN]):
                raw_texts[i][j] = f"({style.format_number(row[RECALL_RAW_COLUMN], CELL_DECIMALS)})"
            supports[name] = int(row[SUPPORT_COLUMN])  # same test set for every model
    columns = [f"{name}\nn = {style.format_int(supports[name])}" if name in supports else name for name in CLASSES]
    # reference models have no architecture name
    labels = [style.ARCHITECTURE_NAMES.get(model) or RECALL_REFERENCE_NAMES[model] for model in models]
    image = layout.heatmap_panel(ax, values, texts, labels, columns, missing, raw_texts)
    ax.tick_params(axis="x", labelrotation=90)
    ax.set_xlabel(RECALL_XLABEL)
    return image


def size_power(size: int) -> str:
    """Return ``size`` as a power of ten with a superscript exponent."""
    return f"10{str(len(str(size)) - 1).translate(SUPERSCRIPT_DIGITS)}"


def draw_class_recall(table: pd.DataFrame) -> Figure:
    """Draw the recall per class and model, one heatmap panel per training size.

    Parameters
    ----------
    table : DataFrame
        One row per cell and class with ``model``, ``train_size``, ``status``, ``probe``, ``corrected``,
        ``class``, ``recall_effective``, ``recall_raw`` and ``support``.

    Returns
    -------
    Figure
        Panels (a) to (c). Color and upper value show the corrected recall, the value in brackets the raw
        recall of corrected models.
    """
    rows = len(ARCHITECTURES) + len(REFERENCES)
    with style.context():
        fig, axes = plt.subplots(
            1,
            len(SIZES),
            figsize=(style.DOUBLE_COLUMN_WIDTH_IN, layout.row_height(rows) + HEATMAP_LABEL_ROOM_IN),
            sharey=True,
        )
        images = [recall_panel(ax, table, size) for ax, size in zip(axes, SIZES, strict=True)]
        layout.panel_letters(axes, [f"{size_power(size)} training welds" for size in SIZES])
        # panels share a fixed color range, so the last image serves the colorbar
        layout.shared_colorbar(fig, images[-1], axes, RECALL_COLORBAR)
        notes = [RECALL_RAW_NOTE]
        for name in probe_architectures(table):
            notes.append(
                f"{PROBE_MARK} {name} at {size_power(LARGEST)} training welds: additional run without time limit"
            )
        layout.footnote_below(fig, axes, [layout.note_handle(note) for note in notes])
    return fig


def train_test_panel(ax: Axes, table: pd.DataFrame, model: str, metric: str) -> None:
    """Draw train, raw and corrected test values of one model and metric."""
    rows = table[(table[MODEL_COLUMN] == model) & (table[METRIC_COLUMN] == metric)].set_index(SIZE_COLUMN)
    rows = rows.reindex(list(SIZES))  # row order follows SIZES, the x values of all three curves
    ax.plot(
        SIZES,
        rows[TRAIN_COLUMN],
        **TRAIN_STYLE,
        color=GREY,
        linewidth=LINE_WIDTH,
        markersize=TRAIN_MARKER_SIZE,
    )
    ax.plot(
        SIZES,
        rows[TEST_RAW_COLUMN],
        **TEST_RAW_STYLE,
        color=style.ARCHITECTURE_COLORS[model],
        linewidth=LINE_WIDTH,
        markersize=TEST_MARKER_SIZE,
        markeredgewidth=TEST_EDGE_WIDTH,
    )
    ax.plot(
        SIZES,
        rows[TEST_EFFECTIVE_COLUMN],
        **TEST_EFFECTIVE_STYLE,
        color=style.ARCHITECTURE_COLORS[model],
        linewidth=LINE_WIDTH,
        markersize=CORRECTED_MARKER_SIZE,
        markeredgewidth=CORRECTED_EDGE_WIDTH,
    )
    for size, row in rows.iterrows():
        if row[STATUS_COLUMN] != STATUS_OK:
            # failed cell has no values, so its status label stands in
            ax.text(
                size,
                STATUS_Y,
                STATUS_LABELS.get(row[STATUS_COLUMN], row[STATUS_COLUMN]),
                transform=ax.get_xaxis_transform(),  # STATUS_Y counts in axes height, not in metric units
                ha="center",
                fontsize=TEXT_PT,
                color=GREY,
            )
        elif bool(row[PROBE_COLUMN]):  # cell from the additional run without time limit
            # mark clears all three curves at this size
            top = np.nanmax(row[[TRAIN_COLUMN, TEST_RAW_COLUMN, TEST_EFFECTIVE_COLUMN]].to_numpy(dtype=float))
            ax.annotate(
                PROBE_MARK,
                (size, top),
                xytext=PROBE_OFFSET_PT,
                textcoords="offset points",
                fontsize=COMPARE_TEXT_PT + 1,
                color=DARK,
            )
    log_size_axis(ax, SIZES, SIZE_LABELS, LOG_X_MARGIN)
    ax.set_ylim(-EDGE_PAD, 1 + EDGE_PAD)
    ax.set_yticks(Y_TICKS)
    ax.yaxis.set_major_formatter(style.axis_formatter(1))


def draw_generalization_train_test(table: pd.DataFrame) -> Figure:
    """Draw train and test values per architecture and metric over size.

    Parameters
    ----------
    table : DataFrame
        One row per cell and metric with ``model``, ``train_size``, ``metric``, ``status``, ``probe``,
        ``train``, ``test_raw`` and ``test_effective``. Cells without a result hold NaN values.

    Returns
    -------
    Figure
        Metrics by row, architectures by column, with a legend above.
    """
    # drawn in the matplotlib default style, not the seaborn style of lib.visualization.common
    with plt.style.context("default"), style.context(), plt.rc_context(TRAIN_TEST_RC):
        fig, axes = plt.subplots(
            len(METRICS),
            len(ARCHITECTURES),
            figsize=(style.DOUBLE_COLUMN_WIDTH_IN, TRAIN_TEST_HEIGHT_IN),
            layout="constrained",
            sharex=True,
            sharey=True,
        )
        for r, metric in enumerate(METRICS):
            for c, model in enumerate(ARCHITECTURES):
                ax = axes[r, c]
                train_test_panel(ax, table, model, metric)
                if r == 0:
                    ax.set_title(style.ARCHITECTURE_NAMES[model], pad=TITLE_PAD)
                if c == 0:
                    ax.set_ylabel(TRAIN_TEST_LABELS[metric])
        handles = [
            Line2D([], [], **TRAIN_STYLE, color=GREY, markersize=TRAIN_MARKER_SIZE, label="Train"),
            Line2D([], [], **TEST_RAW_STYLE, color=DARK, markersize=TEST_MARKER_SIZE, label="Test uncorrected"),
            Line2D(
                [],
                [],
                **TEST_EFFECTIVE_STYLE,
                color=DARK,
                markersize=CORRECTED_LEGEND_MARKER_SIZE,
                label="Test corrected",
            ),
        ]
        fig.supxlabel(TRAIN_TEST_XLABEL, fontsize=COMPARE_TEXT_PT)
        fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=COMPARE_TEXT_PT)
        fig.canvas.draw()  # draw inside the style block, so ticks and layout keep this style when the figure is saved
    return fig


def prior_correction_panel(ax: Axes, table: pd.DataFrame, metric: str, sizes: list[int]) -> None:
    """Draw one metric of every prior-correction line over training size."""
    for line in PRIOR_LINE_ORDER:
        sub = table[table[LINE_COLUMN] == line].sort_values(SIZE_COLUMN)
        if sub.empty:
            continue
        label, color, marker, linestyle = PRIOR_LINE_STYLES[line]
        ax.plot(
            sub[SIZE_COLUMN],
            sub[metric],
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=CURVE_WIDTH,
            label=label,
        )
    log_size_axis(ax, sizes, [style.format_int(size) for size in sizes], LOG_X_MARGIN)
    ax.set_xlabel(AXIS_TRAINING_SIZE)
    values = table[metric].dropna().to_numpy(dtype=float)
    low, high = float(np.min(values)), float(np.max(values))
    span = high - low
    pad = span * PRIOR_Y_PAD_FRACTION if span > 0 else style.DEGENERATE_SPAN_PAD
    # upper limit keeps the pad from passing the metric maximum
    ax.set_ylim(low - pad, min(high + pad, PRIOR_Y_UPPER_LIMIT))
    ax.yaxis.set_major_formatter(style.axis_formatter(PRIOR_VALUE_DECIMALS))


def draw_prior_correction_matrix(table: pd.DataFrame) -> Figure:
    """Draw raw and prior-adjusted TabPFN vs. default XGBoost across metrics.

    Parameters
    ----------
    table : DataFrame
        Columns ``train_size``, ``line`` (in ``PRIOR_LINE_ORDER``), and each metric in ``METRICS``.

    Returns
    -------
    Figure
        Three metric panels over log10 training size with a shared legend below.
    """
    sizes = sorted(int(size) for size in table[SIZE_COLUMN].unique())
    with style.context(), plt.rc_context({"font.family": SUBSCRIPT_FONTS}):
        fig, axes = plt.subplots(
            1, len(METRICS), figsize=(style.DOUBLE_COLUMN_WIDTH_IN, PRIOR_MATRIX_HEIGHT_IN), sharex=True
        )
        for ax, metric in zip(axes, METRICS, strict=True):
            prior_correction_panel(ax, table, metric, sizes)
        layout.panel_letters(axes, [style.METRIC_LABELS[metric] for metric in METRICS])
        fig.tight_layout()
        handles, _ = axes[0].get_legend_handles_labels()
        layout.bottom_legend(fig, handles, ncol=PRIOR_LEGEND_COLUMNS)
    return fig


def format_size_power(size: int) -> str:
    """Return ``$10^k$`` for powers of ten, else a formatted integer."""
    if size > 0:
        exponent = round(math.log10(size))
        if 10**exponent == size:
            return f"$10^{exponent}$"
    return style.format_int(size)


def draw_tabpfn_feature_subsets(table: pd.DataFrame) -> Figure:
    """Draw bars for the three primary TabPFN feature subsets across sizes.

    Parameters
    ----------
    table : DataFrame
        Columns ``train_size``, ``subset``, and ``balanced_accuracy``.

    Returns
    -------
    Figure
        Grouped bar chart comparing metadata-only, catch22-only, and combined features.
    """
    sizes = sorted(int(size) for size in table[SIZE_COLUMN].unique())
    centers = np.arange(len(sizes), dtype=float)
    offsets = np.array([-1.0, 0.0, 1.0]) * SUBSET_GROUP_STEP
    width = SUBSET_GROUP_STEP * SUBSET_BAR_FILL
    indexed = table.set_index([SIZE_COLUMN, SUBSET_COLUMN])[BALANCED_ACCURACY_COLUMN]

    with style.context():
        fig, ax = plt.subplots(figsize=(style.DOUBLE_COLUMN_WIDTH_IN, SUBSET_FIGURE_HEIGHT_IN))
        for offset, subset in zip(offsets, MAIN_FIGURE_SUBSETS, strict=True):
            label, color = SUBSET_SERIES[subset]
            values = [float(indexed.loc[(size, subset)]) for size in sizes]
            positions = (centers + offset).tolist()
            ax.bar(positions, values, width=width, color=color, label=label, zorder=SUBSET_BAR_ZORDER)
            style.label_bars(ax, positions, values, SUBSET_VALUE_DECIMALS, color=color)
        ax.axhline(
            CHANCE_BALANCED_ACCURACY,
            color=style.REFERENCE_COLOR,
            linestyle=CHANCE_LINESTYLE,
            linewidth=layout.REFERENCE_WIDTH,
            label=f"Chance level ({style.format_number(CHANCE_BALANCED_ACCURACY, CHANCE_DECIMALS)})",
            zorder=CHANCE_LINE_ZORDER,
        )
        ax.set_xticks(centers)
        ax.set_xticklabels([format_size_power(size) for size in sizes])
        ax.set_xlabel(TRAIN_TEST_XLABEL)
        ax.set_ylabel(style.METRIC_LABELS["balanced_accuracy"])
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(style.axis_formatter(1))
        ax.grid(axis="x", visible=False)
        ax.legend(ncol=SUBSET_LEGEND_COLUMNS, loc="upper left")
        fig.tight_layout()
    return fig


FIGURES: dict[str, Callable[[pd.DataFrame], Figure]] = {
    STEM_TRAINING_SIZE: draw_training_size_metrics,
    STEM_CLASS_RECALL: draw_class_recall,
    STEM_TRAIN_TEST: draw_generalization_train_test,
    STEM_PRIOR_MATRIX: draw_prior_correction_matrix,
    STEM_TABPFN_SUBSETS: draw_tabpfn_feature_subsets,
}
FIGURE_DPI = {STEM_TRAIN_TEST: TRAIN_TEST_DPI}
