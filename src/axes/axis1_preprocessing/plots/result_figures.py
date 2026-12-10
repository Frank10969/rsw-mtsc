"""Result figures of axis 1, drawn from the exported figure tables."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from axes.axis1_preprocessing.core.pipelines import N_SEED_REPEATS, NORM_LEVELS, TRIM_LEVELS
from lib.columns import CHANNEL_COLUMNS
from lib.constants import PHASE_BOUNDARIES
from lib.visualization import style
from lib.visualization.layout import REFERENCE_WIDTH, bottom_legend, panel_letters, reference_handle

STEM_PRIMARY = "primary_metrics"
STEM_GAP = "generalization_gap"
STEM_CONFUSION = "confusion_matrices"
STEM_ATTRIBUTION_OCCLUSION = "attribution_mean_occlusion"
STEM_NORMALIZATION_FORCE = "normalization_force"
STEM_ATTRIBUTION_CURVES_BURNT_SPOT = "attribution_curves_burnt_spot"
OPTIONAL_STEMS = frozenset({STEM_ATTRIBUTION_CURVES_BURNT_SPOT})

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
CHANNEL_COLUMN = "channel"
CLASS_COLUMN = "quality_class"
WINDOW_START_COLUMN = "window_start"
WINDOW_END_COLUMN = "window_end"
ATTRIBUTION_COLUMN = "attribution"
N_COLUMN = "n"
TIMESTEP_COLUMN = "timestep"
Q25_COLUMN = "q25"
MEDIAN_COLUMN = "median"
Q75_COLUMN = "q75"
METHOD_COLUMN = "method"
SIGNAL_COLUMN = "mean_signal"

NORM_LABELS = {"none": "none", "global_z": "global", "instance_z": "instance", "point_z": "point"}
NORM_HEADER_LABELS = {"none": "none", "global_z": "global z", "instance_z": "instance z", "point_z": "point z"}
NORM_CODES = {"none": "N1", "global_z": "N2", "instance_z": "N3", "point_z": "N4"}
TRIM_LABELS = {"pad": "pad (all phases)", "main": "MAIN window"}
TRIM_SHORT_LABELS = {"pad": "pad", "main": "MAIN"}
TRIM_LINESTYLES: dict[str, str] = {"pad": "-", "main": "--"}
# pad is filled blue, MAIN is hollow and hatched orange.
TRIM_COLORS = {"pad": style.OKABE_ITO_BLUE, "main": style.OKABE_ITO_ORANGE}
MAIN_HATCH = "////"

CHANNELS = tuple(CHANNEL_COLUMNS)
CHANNEL_SYMBOLS = {"displacement": "$s$", "force": "$F$", "resistance": "$R$"}
CHANNEL_UNIT_LABELS = {
    "displacement": "$s$ in mm",
    "force": "$F$ in kN",
    "resistance": "$R$ in \u03bc\u03a9",
}
CLASS_DISPLAY_ORDER = ("OK", "Surface Defect", "Burnt Spot", "Critical Error")
CLASS_COLORS = {
    "OK": style.OKABE_ITO_SKY_BLUE,
    "Surface Defect": style.OKABE_ITO_GREEN,
    "Burnt Spot": style.OKABE_ITO_ORANGE,
    "Critical Error": style.OKABE_ITO_VERMILLION,
}
CLASS_LINESTYLES: dict[str, str] = {
    "OK": "-",
    "Surface Defect": "-.",
    "Burnt Spot": "--",
    "Critical Error": ":",
}
ATTRIBUTION_METHODS = ("lime", "occlusion")
METHOD_LABELS = {"lime": "LIME", "occlusion": "Occlusion"}
ATTRIBUTION_CMAP = "plasma"
COLORBAR_PERCENTILES = (2, 98)
PHASE_SHADE_ALPHA = 0.06
SPREAD_ALPHA = 0.22
ZERO_LINE_WIDTH = 0.5
CURVE_LINE_WIDTH = 0.8
ATTRIBUTION_LINE_WIDTH = 2.0
COLORBAR_SHRINK = 0.8
TIMESTEP_LABEL = "Timestep"
PHASE_TICKS_NARROW = [PHASE_BOUNDARIES["PRE"][1], PHASE_BOUNDARIES["MAIN"][1]]
ATTRIBUTION_HEIGHT_IN = 4.3
NORM_FORCE_HEIGHT_IN = 2.75
CURVES_BURNT_SPOT_HEIGHT_IN = 4.5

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


def reference_is_far(low: float, high: float, reference: float) -> bool:
    """Return whether ``reference`` lies far outside [low, high].

    Far means more than ``REFERENCE_FAR_SPANS`` times the range away.
    """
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


def cell_panel(ax: Axes, panel: pd.DataFrame, ylabel: str) -> bool:
    """Draw one metric as bars and return whether a baseline line was drawn."""
    draw_bars(ax, panel)
    low, high = float(panel[MIN_COLUMN].min()), float(panel[MAX_COLUMN].max())
    values = [low, high]
    has_line = False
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
    ax.set_ylabel(f"{ylabel}\n{CUT_MARK}" if bottom > 0 else ylabel)  # label flags a truncated axis
    ax.set_xticks(range(len(NORM_LEVELS)))
    ax.set_xticklabels([f"{NORM_LABELS[norm]}\n{NORM_CODES[norm]}" for norm in NORM_LEVELS])
    ax.set_xlim(-X_PAD, len(NORM_LEVELS) - 1 + X_PAD)
    ax.set_xlabel(AXIS_NORM)
    ax.grid(axis="x", visible=False)
    return has_line


def draw_cell_panels(table: pd.DataFrame, ylabels: Sequence[str]) -> Figure:
    """Draw one bar panel per metric over normalization, y axis truncated.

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
            if cell_panel(ax, panel, ylabel):
                has_line = True
        panel_letters(panels)
        # legend after the layout pass
        # tight_layout ignores figure legends
        fig.tight_layout()
        handles = trim_handles()
        if has_line:
            handles.append(reference_handle(POINT_REFERENCE))
        bottom_legend(fig, handles, ncol=len(handles), numpoints=SPAN_LEGEND_POINTS)
    return fig


def draw_primary_metrics(table: pd.DataFrame) -> Figure:
    """Draw test Balanced Accuracy, F1-macro and MCC against the point baseline."""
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
    """Draw one row-normalized matrix with the seed range on the diagonal."""
    shape = (len(classes), len(classes))
    shares, low, high = (
        cell[column].to_numpy(dtype=float).reshape(shape)
        for column in (SHARE_COLUMN, SHARE_MIN_COLUMN, SHARE_MAX_COLUMN)
    )
    image = ax.imshow(shares, cmap="Blues", vmin=style.SHARE_VMIN, vmax=style.SHARE_VMAX)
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
                        style.CENTER,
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


def shade_pre_post_phases(ax: Axes) -> None:
    """Shade PRE and POST welding phases on the common timeline."""
    for phase in ("PRE", "POST"):
        ax.axvspan(
            *PHASE_BOUNDARIES[phase],
            color=style.REFERENCE_COLOR,
            alpha=PHASE_SHADE_ALPHA,
            linewidth=0,
        )


def mean_occlusion_panel(ax: Axes, profiles: pd.DataFrame) -> dict[str, int]:
    """Draw the pad and MAIN profiles of one class and channel.

    Returns the number of welds per drawn trim level.
    """
    counts: dict[str, int] = {}
    shade_pre_post_phases(ax)
    for trim in TRIM_LEVELS:
        sub = profiles[profiles[TRIM_COLUMN] == trim].sort_values(WINDOW_START_COLUMN)
        # class can lack a trim level
        if sub.empty:
            continue
        counts[trim] = int(sub[N_COLUMN].iloc[0])  # n repeats on every window row
        # stairs take one more edge than values
        edges = np.append(sub[WINDOW_START_COLUMN].to_numpy(dtype=float), float(sub[WINDOW_END_COLUMN].iloc[-1]))
        ax.stairs(
            sub[ATTRIBUTION_COLUMN].to_numpy(dtype=float),
            edges,
            label=TRIM_LABELS[trim],
            color=TRIM_COLORS[trim],
            linestyle=TRIM_LINESTYLES[trim],
        )
    ax.axhline(0.0, color=style.REFERENCE_COLOR, linewidth=ZERO_LINE_WIDTH)
    return counts


def draw_attribution_mean_occlusion(table: pd.DataFrame) -> Figure:
    """Draw class-mean Occlusion attributions for pad and MAIN N2 models.

    Parameters
    ----------
    table : DataFrame
        Columns ``trim, quality_class, channel, window_start, window_end,
        attribution, n``.

    Returns
    -------
    Figure
        Channel-by-class grid comparing pad and MAIN mean Occlusion profiles.
    """
    classes = sorted(str(name) for name in table[CLASS_COLUMN].unique())
    timeline_end = PHASE_BOUNDARIES["POST"][1]  # POST ends the common timeline
    with style.context():
        fig, axes = plt.subplots(
            len(CHANNELS),
            len(classes),
            figsize=(style.DOUBLE_COLUMN_WIDTH_IN, ATTRIBUTION_HEIGHT_IN),
            sharex=True,
            sharey="row",
            squeeze=False,
            layout="constrained",
        )
        for col_idx, quality_class in enumerate(classes):
            counts: dict[str, int] = {}
            for row_idx, channel in enumerate(CHANNELS):
                ax = axes[row_idx, col_idx]
                profiles = table[(table[CLASS_COLUMN] == quality_class) & (table[CHANNEL_COLUMN] == channel)]
                counts.update(mean_occlusion_panel(ax, profiles))  # counts per trim level, same for every channel
                ax.set_xlim(0, timeline_end)
                if col_idx == 0:
                    ax.set_ylabel(f"Attribution {CHANNEL_SYMBOLS[channel]}")
            n_pad = counts.get("pad", 0)
            n_main = counts.get("main", 0)
            axes[0, col_idx].set_title(
                f"{quality_class}\n$n_\\mathrm{{pad}} = {n_pad}$\n$n_\\mathrm{{MAIN}} = {n_main}$"
            )
            axes[-1, col_idx].set_xlabel(TIMESTEP_LABEL)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    return fig


def draw_normalization_force(table: pd.DataFrame) -> Figure:
    """Draw force-channel class medians and IQR bands across N1 to N4.

    Parameters
    ----------
    table : DataFrame
        Columns ``norm, quality_class, timestep, q25, median, q75``, optionally
        filtered by ``channel == "force"``.

    Returns
    -------
    Figure
        Four-panel comparison across ``none``, ``global_z``, ``instance_z``
        and ``point_z``.
    """
    # table without channel column holds force only
    frame = table[table[CHANNEL_COLUMN] == "force"] if CHANNEL_COLUMN in table.columns else table
    # fixed class order, absent classes skipped
    present_classes = [name for name in CLASS_DISPLAY_ORDER if name in set(frame[CLASS_COLUMN])]
    timeline_end = PHASE_BOUNDARIES["POST"][1]  # POST ends the common timeline
    with style.context():
        fig, axes = plt.subplots(
            1,
            len(NORM_LEVELS),
            figsize=(style.DOUBLE_COLUMN_WIDTH_IN, NORM_FORCE_HEIGHT_IN),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        for col_idx, norm in enumerate(NORM_LEVELS):
            ax = axes[0, col_idx]
            shade_pre_post_phases(ax)
            by_norm = frame[frame[NORM_COLUMN] == norm]
            for quality_class in present_classes:
                curve = by_norm[by_norm[CLASS_COLUMN] == quality_class].sort_values(TIMESTEP_COLUMN)
                timesteps = curve[TIMESTEP_COLUMN].to_numpy(dtype=float)
                color = CLASS_COLORS[quality_class]
                ax.fill_between(
                    timesteps,
                    curve[Q25_COLUMN].to_numpy(dtype=float),
                    curve[Q75_COLUMN].to_numpy(dtype=float),
                    color=color,
                    alpha=SPREAD_ALPHA,
                    linewidth=0,
                )
                ax.plot(
                    timesteps,
                    curve[MEDIAN_COLUMN].to_numpy(dtype=float),
                    color=color,
                    linestyle=CLASS_LINESTYLES[quality_class],
                    label=quality_class,
                )
            ax.set_xlim(0, timeline_end)
            ax.set_xticks(PHASE_TICKS_NARROW)
            ax.set_xlabel(TIMESTEP_LABEL)
            ax.set_title(f"{NORM_HEADER_LABELS[norm]} ({NORM_CODES[norm]})")
            ax.set_ylabel("$F$ in kN" if norm == "none" else "$F$ (normalized)")
        # loc outside needs constrained layout
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    return fig


def attribution_norm(table: pd.DataFrame, method: str) -> Normalize:
    """Return a Normalize clipped at the 2nd and 98th window percentiles."""
    sub = table[(table[METHOD_COLUMN] == method) & table[ATTRIBUTION_COLUMN].notna()]
    unique_windows = sub.drop_duplicates([TRIM_COLUMN, CHANNEL_COLUMN, WINDOW_START_COLUMN])
    low, high = np.percentile(unique_windows[ATTRIBUTION_COLUMN].to_numpy(dtype=float), COLORBAR_PERCENTILES)
    return Normalize(float(low), float(high))


def draw_colored_curve(
    ax: Axes,
    timesteps: np.ndarray,
    signal: np.ndarray,
    attributions: np.ndarray,
    norm: Normalize,
) -> None:
    """Plot a gray raw curve with ``plasma``-colored attribution segments.

    Parameters
    ----------
    ax : Axes
        Target subplot axes.
    timesteps : ndarray of shape (n_timepoints,)
        Timeline coordinates matching ``signal``.
    signal : ndarray of shape (n_timepoints,)
        Raw mean signal trajectory.
    attributions : ndarray of shape (n_timepoints,)
        Window attribution values aligned per timestep, or NaN outside trimmed windows.
    norm : Normalize
        Color normalization mapping attribution values onto ``ATTRIBUTION_CMAP``.
    """
    ax.plot(timesteps, signal, color=style.REFERENCE_COLOR, linewidth=CURVE_LINE_WIDTH)
    points = np.column_stack([timesteps, signal])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    seg_values = attributions[:-1]
    valid = np.isfinite(seg_values)
    cmap = plt.get_cmap(ATTRIBUTION_CMAP)
    ax.add_collection(
        LineCollection(
            segments[valid],
            colors=cmap(norm(seg_values[valid])),
            linewidths=ATTRIBUTION_LINE_WIDTH,
            capstyle="butt",
        )
    )


def draw_attribution_curves_burnt_spot(table: pd.DataFrame) -> Figure:
    """Draw Burnt Spot mean raw curves colored by LIME and Occlusion attribution.

    Parameters
    ----------
    table : DataFrame
        Columns ``method, trim, channel, timestep, window_start, window_end,
        mean_signal, attribution, n``.

    Returns
    -------
    Figure
        Channel-by-(method, trim) grid with ``plasma`` colorbars clipped at
        ``(2, 98)`` percentiles and a white zero marker.
    """
    columns = [(method, trim) for method in ATTRIBUTION_METHODS for trim in TRIM_LEVELS]
    # one color scale per method, shared by its trim columns
    norms = {method: attribution_norm(table, method) for method in ATTRIBUTION_METHODS}
    timeline_end = PHASE_BOUNDARIES["POST"][1]  # POST ends the common timeline
    with style.context():
        fig, axes = plt.subplots(
            len(CHANNELS),
            len(columns),
            figsize=(style.DOUBLE_COLUMN_WIDTH_IN, CURVES_BURNT_SPOT_HEIGHT_IN),
            sharex=True,
            sharey="row",
            squeeze=False,
            layout="constrained",
        )
        for col_idx, (method, trim) in enumerate(columns):
            sub_col = table[(table[METHOD_COLUMN] == method) & (table[TRIM_COLUMN] == trim)]
            n_val = int(sub_col[N_COLUMN].iloc[0])  # n repeats on every row
            axes[0, col_idx].set_title(f"{METHOD_LABELS[method]} {TRIM_SHORT_LABELS[trim]}\n$n = {n_val}$")
            axes[-1, col_idx].set_xlabel(TIMESTEP_LABEL)
            for row_idx, channel in enumerate(CHANNELS):
                ax = axes[row_idx, col_idx]
                shade_pre_post_phases(ax)
                sub_ch = sub_col[sub_col[CHANNEL_COLUMN] == channel].sort_values(TIMESTEP_COLUMN)
                draw_colored_curve(
                    ax,
                    sub_ch[TIMESTEP_COLUMN].to_numpy(dtype=float),
                    sub_ch[SIGNAL_COLUMN].to_numpy(dtype=float),
                    sub_ch[ATTRIBUTION_COLUMN].to_numpy(dtype=float),
                    norms[method],
                )
                ax.set_xlim(0, timeline_end)
                if col_idx == 0:
                    ax.set_ylabel(CHANNEL_UNIT_LABELS[channel])
        # one colorbar per method, spanning its trim columns
        cmap = plt.get_cmap(ATTRIBUTION_CMAP)
        for m_idx, method in enumerate(ATTRIBUTION_METHODS):
            span = len(TRIM_LEVELS)
            cbar = fig.colorbar(
                ScalarMappable(norms[method], cmap),
                ax=axes[:, m_idx * span : (m_idx + 1) * span],
                label=METHOD_LABELS[method],
                location="bottom",
                extend="both",  # the percentile clip leaves values outside the scale
                shrink=COLORBAR_SHRINK,
            )
            # zero marker only where the scale crosses zero
            if norms[method].vmin < 0 < norms[method].vmax:
                cbar.ax.axvline(0, color="white")
    return fig


FIGURES: dict[str, Callable[[pd.DataFrame], Figure]] = {
    STEM_PRIMARY: draw_primary_metrics,
    STEM_GAP: draw_generalization_gap,
    STEM_CONFUSION: draw_confusion_matrices,
    STEM_ATTRIBUTION_OCCLUSION: draw_attribution_mean_occlusion,
    STEM_NORMALIZATION_FORCE: draw_normalization_force,
    STEM_ATTRIBUTION_CURVES_BURNT_SPOT: draw_attribution_curves_burnt_spot,
}
