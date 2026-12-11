"""Result figures of axis 3, drawn from the exported figure data tables."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from axes.axis3_heterogeneity.core.artifact_layout import ALL_MATERIALS, COMPARISON_METRICS, LEVEL_ORDER
from lib.visualization import style
from lib.visualization.confusion import confusion_cell_text, draw_confusion_panel

METRIC_COMPARISON_STEM = "metric_comparison_levels"
CONFUSION_STEM = "confusion_matrices_levels"
GAP_STEM = "generalization_gap_levels"
MATERIAL_STEM = "material_groups"
ABLATION_STEM = "metadata_ablation"
CONTEXT_SCALING_STEM = "context_scaling"
CONTEXT_SCALING_NO_CE_STEM = "context_scaling_no_ce"

AXIS_LEVEL = "Heterogeneity level"
AXIS_CONTEXT_ROWS = "Context rows per model"
AXIS_MATERIAL = "Material group"
AXIS_PREDICTED = "Predicted class"
AXIS_TRUE = "True class"
BALANCED_ACCURACY_LABEL = style.METRIC_LABELS["balanced_accuracy"]

MATERIAL_ORDER = ("ahss", "conv_steel", "phs")
MATERIAL_LABELS = {ALL_MATERIALS: "aggregated", "ahss": "AHSS", "conv_steel": "conventional steel", "phs": "PHS"}

BAR_EDGE_WIDTH = 0.5

METRIC_FIGURE_HEIGHT_IN = 2.6
METRIC_BAR_WIDTH = 0.62
# baseline as a margin note in the top right corner
# the arrow points to where it lies outside the y range
FLOOR_MARK_X = 0.98
FLOOR_MARK_INSET = 0.02
FLOOR_MARK_PT = style.BASE_FONT_PT - 2
FLOOR_MARK_HEADROOM = 0.45
ARROW_UP = "\N{UPWARDS ARROW}"
ARROW_DOWN = "\N{DOWNWARDS ARROW}"

# square cells
# the figure height follows from title, panel and rotated class names under a tight crop
CONFUSION_FIGSIZE = (7.2, 3.3)
CONFUSION_WIDTH_RATIOS = [1, 1, 1, 0.05]
CONFUSION_GRID = {"left": 0.13, "right": 0.93, "top": 0.86, "bottom": 0.30, "wspace": 0.1}
CONFUSION_ANNOT_PT = 5.5
CONFUSION_TICK_PT = 6.0
CONFUSION_AXIS_PT = CONFUSION_TICK_PT + 0.5
CONFUSION_TITLE_PT = 7.5

# the train bar keeps the level color, pale and hatched, so both sides stay apart in grayscale
GAP_FIGURE_HEIGHT_IN = 3.1
GAP_BAR_WIDTH = 0.34
GAP_TRAIN_HATCH = "///"
GAP_TRAIN_FACE_ALPHA = 0.3
GAP_TRAIN_EDGE_WIDTH = 0.7
# the value label sits 3 pt above the bar
# the gap label sits above it
GAP_LABEL_OFFSET_PT = 13
GAP_LABEL_HEADROOM = 0.24
GAP_LEGEND_ANCHOR = (style.CENTER, -0.07)

MATERIAL_FIGURE_HEIGHT_IN = 3.4
MATERIAL_XLIM_LEFT = -0.35
MATERIAL_SEPARATOR_X = 0.5
MATERIAL_XLIM_RIGHT_PAD = 0.5
SEPARATOR_WIDTH = 0.8
# two labels at one x closer than this collide
# the lower one moves below its point
LABEL_COLLISION_THRESHOLD = 0.004
LABEL_OFFSET_ABOVE = 6
LABEL_OFFSET_BELOW = -6
LABEL_STACK_STEP = 9
STACKED_COLLISION_FACTOR = 2

ABLATION_FIGSIZE = (4.2, 2.6)
ABLATION_BAR_WIDTH = 0.36
ABLATION_HEADROOM = 0.18
FEATURE_SPACE_FULL = "full"
FEATURE_SPACE_CATCH22 = "catch22"
FEATURE_SPACE_COLORS = {FEATURE_SPACE_FULL: style.OKABE_ITO_BLUE, FEATURE_SPACE_CATCH22: style.OKABE_ITO_YELLOW}
FEATURE_SPACE_LABELS = {FEATURE_SPACE_FULL: "all features", FEATURE_SPACE_CATCH22: "Catch22 only"}

CONTEXT_SCALING_FIGURE_HEIGHT_IN = 4.0
CONTEXT_SCALING_LOG_BASE = 2
CONTEXT_SCALING_MARKER = "o"
CONTEXT_SCALING_MAIN_RUN_MARKER_SIZE = 60
CONTEXT_SCALING_MAIN_RUN_EDGE_WIDTH = 0.6
CONTEXT_SCALING_MAIN_RUN_LABEL = "D-HI main run (one draw)"
CONTEXT_SCALING_REFERENCE_LEVELS = ("D-M", "D-LO")
CONTEXT_SCALING_REFERENCE_WIDTH = 1.0
CONTEXT_SCALING_REFERENCE_OFFSET_PT = (-4, 3)
CONTEXT_SCALING_TICK_ROTATION = 40
SPREAD_ALPHA = 0.22


def floor_mark(ax: Axes, value: float) -> None:
    """Write the point baseline in the top right corner with a direction arrow."""
    above = value > ax.get_ylim()[1]
    ax.text(
        FLOOR_MARK_X,
        1.0 - FLOOR_MARK_INSET,
        f"{style.REFERENCE_LABELS['baseline_point']}\n"
        f"{style.format_number(value, style.VALUE_LABEL_DECIMALS)} {ARROW_UP if above else ARROW_DOWN}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=FLOOR_MARK_PT,
        color=style.REFERENCE_COLOR,
    )


def figure_metric_comparison(data: pd.DataFrame) -> Figure:
    """Draw one bar panel per metric with the levels and the point baseline note.

    Parameters
    ----------
    data : DataFrame
        Columns ``level, metric, value, baseline_point``, one row per level and metric.

    Returns
    -------
    Figure
        Rendered comparison figure.
    """
    positions = list(range(len(LEVEL_ORDER)))
    colors = [style.LEVEL_COLORS[level] for level in LEVEL_ORDER]
    with style.context():
        fig, axes = plt.subplots(
            1, len(COMPARISON_METRICS), figsize=(style.DOUBLE_COLUMN_WIDTH_IN, METRIC_FIGURE_HEIGHT_IN)
        )
        for ax, metric in zip(axes.flat, COMPARISON_METRICS, strict=True):
            rows = data[data["metric"] == metric].set_index("level").loc[list(LEVEL_ORDER)]
            values = rows["value"].tolist()
            ax.bar(
                positions, values, color=colors, width=METRIC_BAR_WIDTH, edgecolor="white", linewidth=BAR_EDGE_WIDTH
            )
            style.label_bars(ax, positions, values)
            ax.set_xticks(positions)
            ax.set_xticklabels(LEVEL_ORDER)
            low, high = style.tight_ylim(values)
            ax.set_ylim(low, high + (high - low) * FLOOR_MARK_HEADROOM)
            ax.set_title(style.METRIC_LABELS[metric])
            ax.set_xlabel(AXIS_LEVEL)
            floor_mark(ax, float(rows["baseline_point"].iloc[0]))
        fig.tight_layout()
    return fig


def figure_confusion_matrices(data: pd.DataFrame) -> Figure:
    """Draw the row-normalized confusion matrix of each level with one colorbar.

    Parameters
    ----------
    data : DataFrame
        Columns ``level, n_partitions, balanced_accuracy, true_class, predicted_class, count, row_share``,
        classes in display order.

    Returns
    -------
    Figure
        Rendered confusion matrix figure.
    """
    with style.context():
        fig = plt.figure(figsize=CONFUSION_FIGSIZE)
        grid = fig.add_gridspec(1, len(LEVEL_ORDER) + 1, width_ratios=CONFUSION_WIDTH_RATIOS, **CONFUSION_GRID)
        cbar_ax = fig.add_subplot(grid[0, len(LEVEL_ORDER)])
        cbar_ax.tick_params(labelsize=CONFUSION_TICK_PT)
        last = len(LEVEL_ORDER) - 1
        for column, level in enumerate(LEVEL_ORDER):
            rows = data[data["level"] == level]
            class_names = list(dict.fromkeys(rows["true_class"]))
            counts, shares = (
                rows.pivot(index="true_class", columns="predicted_class", values=values).loc[class_names, class_names]
                for values in ("count", "row_share")
            )
            ax = fig.add_subplot(grid[0, column])
            draw_confusion_panel(
                ax,
                shares.to_numpy(),
                confusion_cell_text(counts.to_numpy(), shares.to_numpy()),
                class_names,
                style.SHARE_VMIN,
                style.SHARE_VMAX,
                "",
                cbar=column == last,
                cbar_ax=cbar_ax,
                annot_kws={"size": CONFUSION_ANNOT_PT},
                square=True,
            )
            ax.tick_params(labelsize=CONFUSION_TICK_PT)
            ax.set_xlabel(AXIS_PREDICTED, fontsize=CONFUSION_AXIS_PT)
            partitions = int(rows["n_partitions"].iloc[0])
            balanced_accuracy = style.format_number(
                float(rows["balanced_accuracy"].iloc[0]), style.VALUE_LABEL_DECIMALS
            )
            ax.set_title(
                f"{level} ({partitions} {'model' if partitions == 1 else 'models'})\n"
                f"{BALANCED_ACCURACY_LABEL} {balanced_accuracy}",
                fontsize=CONFUSION_TITLE_PT,
                fontweight="bold",
            )
            ax.set_ylabel(AXIS_TRUE if column == 0 else "", fontsize=CONFUSION_AXIS_PT)
            if column > 0:
                ax.set_yticklabels([])
        # square=True shrinks the panels inside their grid cells
        # the colorbar takes the height of the last panel
        ax.apply_aspect()
        panel_box, bar_box = ax.get_position(), cbar_ax.get_position()
        cbar_ax.set_position((bar_box.x0, panel_box.y0, bar_box.width, panel_box.height))
    return fig


def figure_generalization_gap(data: pd.DataFrame) -> Figure:
    """Draw test and train bars per level and metric with the gap above each pair.

    Parameters
    ----------
    data : DataFrame
        Columns ``level, metric, test, train, gap``, one row per level and metric.

    Returns
    -------
    Figure
        Rendered generalization-gap figure.
    """
    colors = [style.LEVEL_COLORS[level] for level in LEVEL_ORDER]
    positions = np.arange(len(LEVEL_ORDER), dtype=float)
    test_positions = (positions - GAP_BAR_WIDTH / 2).tolist()
    train_positions = (positions + GAP_BAR_WIDTH / 2).tolist()
    with style.context():
        fig, axes = plt.subplots(
            1, len(COMPARISON_METRICS), figsize=(style.DOUBLE_COLUMN_WIDTH_IN, GAP_FIGURE_HEIGHT_IN)
        )
        for ax, metric in zip(axes, COMPARISON_METRICS, strict=True):
            # loc fixes level order whatever the row order
            rows = data[data["metric"] == metric].set_index("level").loc[list(LEVEL_ORDER)]
            test_values, train_values = rows["test"].tolist(), rows["train"].tolist()
            ax.bar(
                test_positions,
                test_values,
                width=GAP_BAR_WIDTH,
                color=colors,
                edgecolor="white",
                linewidth=BAR_EDGE_WIDTH,
            )
            ax.bar(
                train_positions,
                train_values,
                width=GAP_BAR_WIDTH,
                color=[to_rgba(color, GAP_TRAIN_FACE_ALPHA) for color in colors],
                edgecolor=colors,
                hatch=GAP_TRAIN_HATCH,
                linewidth=GAP_TRAIN_EDGE_WIDTH,
            )
            style.label_bars(ax, test_positions, test_values)
            style.label_bars(ax, train_positions, train_values)
            tops = np.maximum(test_values, train_values)  # gap label sits above the taller bar of each pair
            for position, gap, top in zip(positions, rows["gap"], tops, strict=True):
                ax.annotate(
                    style.format_signed(gap),
                    (position, top),
                    textcoords="offset points",
                    xytext=(0, GAP_LABEL_OFFSET_PT),
                    ha="center",
                    va="bottom",
                    fontsize=style.LABEL_PT,
                    fontweight="bold",
                )
            low, high = style.tight_ylim(test_values + train_values)
            ax.set_ylim(low, high + (high - low) * GAP_LABEL_HEADROOM)  # headroom keeps the gap labels inside the axes
            ax.set_xticks(positions)
            ax.set_xticklabels(LEVEL_ORDER)
            ax.set_title(style.METRIC_LABELS[metric])
            ax.set_xlabel(AXIS_LEVEL)
        fig.tight_layout()
        # bars take one color per level, so the legend patches use the neutral reference color
        handles = [
            Patch(facecolor=style.REFERENCE_COLOR, edgecolor=style.REFERENCE_COLOR, label="Test"),
            Patch(
                facecolor=to_rgba(style.REFERENCE_COLOR, GAP_TRAIN_FACE_ALPHA),
                edgecolor=style.REFERENCE_COLOR,
                hatch=GAP_TRAIN_HATCH,
                label="Train",
            ),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=GAP_LEGEND_ANCHOR, ncol=len(handles))
    return fig


def label_offsets_per_column(by_series: dict[str, list[float]], series_order: tuple[str, ...]) -> dict[str, list[int]]:
    """Return the label offset in points per series, one entry per column.

    A label goes above its point unless the next higher value is closer than the collision threshold; then
    it goes below. If the higher label already sits below, the threshold doubles, and a third close value
    stacks one line further down.

    Parameters
    ----------
    by_series : dict of str to list of float
        Series name mapped to its values per column, all lists of equal length.
    series_order : tuple of str
        Series names in the order used for tie-breaking and output keys.

    Returns
    -------
    dict of str to list of int
        Series name mapped to vertical label offsets in points, one entry per column.
    """
    n_columns = len(by_series[series_order[0]])
    offsets: dict[str, list[int]] = {series: [] for series in series_order}
    for column in range(n_columns):
        # highest value first, so each label only compares with the next higher one
        ranked = sorted(series_order, key=lambda series: by_series[series][column], reverse=True)
        previous: float | None = None
        previous_offset = LABEL_OFFSET_ABOVE
        for series in ranked:
            value = by_series[series][column]
            if previous is None:  # nothing above the highest value to collide with
                offset = LABEL_OFFSET_ABOVE
            else:
                gap = previous - value
                previous_above = previous_offset > 0  # a label below needs twice the gap to go above again
                if previous_above and gap >= LABEL_COLLISION_THRESHOLD:
                    offset = LABEL_OFFSET_ABOVE
                elif previous_above:
                    offset = LABEL_OFFSET_BELOW
                elif gap >= STACKED_COLLISION_FACTOR * LABEL_COLLISION_THRESHOLD:
                    offset = LABEL_OFFSET_ABOVE
                elif gap >= LABEL_COLLISION_THRESHOLD:
                    offset = LABEL_OFFSET_BELOW
                else:
                    offset = previous_offset - LABEL_STACK_STEP  # stacked below the label above it
            offsets[series].append(offset)
            previous, previous_offset = value, offset
    return offsets


def figure_material_groups(data: pd.DataFrame) -> Figure:
    """Draw the balanced accuracy of each level aggregated and per material group.

    Parameters
    ----------
    data : DataFrame
        Columns ``scope, level, balanced_accuracy``; ``scope`` is ``ALL_MATERIALS`` or a material group.

    Returns
    -------
    Figure
        Rendered material-group figure.
    """
    scopes = [ALL_MATERIALS, *MATERIAL_ORDER]
    positions = list(range(len(scopes)))
    table = data.set_index(["level", "scope"])["balanced_accuracy"]
    by_level = {level: [float(table.loc[(level, scope)]) for scope in scopes] for level in LEVEL_ORDER}
    offsets = label_offsets_per_column(by_level, LEVEL_ORDER)
    with style.context():
        fig, ax = plt.subplots(figsize=(style.DOUBLE_COLUMN_WIDTH_IN, MATERIAL_FIGURE_HEIGHT_IN))
        for level in LEVEL_ORDER:
            values = by_level[level]
            ax.plot(positions, values, marker=style.LEVEL_MARKERS[level], color=style.LEVEL_COLORS[level], label=level)
            for position, value, offset in zip(positions, values, offsets[level], strict=True):
                ax.annotate(
                    style.format_number(value, style.VALUE_LABEL_DECIMALS),
                    (position, value),
                    textcoords="offset points",
                    xytext=(0, offset),
                    ha="center",
                    va="bottom" if offset > 0 else "top",
                    fontsize=style.BASE_FONT_PT - 2,
                )
        ax.axvline(MATERIAL_SEPARATOR_X, color=style.REFERENCE_COLOR, linewidth=SEPARATOR_WIDTH, linestyle=":")
        ax.set_xticks(positions)
        ax.set_xticklabels([MATERIAL_LABELS[scope] for scope in scopes])
        ax.set_xlim(MATERIAL_XLIM_LEFT, len(scopes) - MATERIAL_XLIM_RIGHT_PAD)
        ax.set_xlabel(AXIS_MATERIAL)
        ax.set_ylabel(BALANCED_ACCURACY_LABEL)
        ax.legend(title=AXIS_LEVEL, loc="lower left")
        fig.tight_layout()
    return fig


def figure_metadata_ablation(data: pd.DataFrame) -> Figure:
    """Draw the balanced accuracy per level, full and Catch22-only features.

    Parameters
    ----------
    data : DataFrame
        Columns ``level, feature_space, n_features, balanced_accuracy``; ``feature_space`` is
        ``FEATURE_SPACE_FULL`` or ``FEATURE_SPACE_CATCH22``.

    Returns
    -------
    Figure
        Rendered metadata-ablation figure.
    """
    positions = np.arange(len(LEVEL_ORDER), dtype=float)
    table = data.set_index(["feature_space", "level"])["balanced_accuracy"]
    n_features = data.groupby("feature_space")["n_features"].first()
    with style.context():
        fig, ax = plt.subplots(figsize=ABLATION_FIGSIZE)
        plotted: list[float] = []
        for sign, space in ((-1, FEATURE_SPACE_FULL), (1, FEATURE_SPACE_CATCH22)):
            values = [float(table.loc[(space, level)]) for level in LEVEL_ORDER]
            bar_positions = (positions + sign * ABLATION_BAR_WIDTH / 2).tolist()
            ax.bar(
                bar_positions,
                values,
                width=ABLATION_BAR_WIDTH,
                color=FEATURE_SPACE_COLORS[space],
                label=f"{FEATURE_SPACE_LABELS[space]} ({n_features[space]} columns)",
                edgecolor="white",
                linewidth=BAR_EDGE_WIDTH,
            )
            style.label_bars(ax, bar_positions, values)
            plotted += values
        ax.set_xticks(positions)
        ax.set_xticklabels(LEVEL_ORDER)
        low, high = style.tight_ylim(plotted)
        ax.set_ylim(low, high + (high - low) * ABLATION_HEADROOM)
        ax.set_xlabel(AXIS_LEVEL)
        ax.set_ylabel(BALANCED_ACCURACY_LABEL)
        ax.legend(loc="upper center", ncol=2)
        fig.tight_layout()
        fig.canvas.draw()  # render inside the style context so draw-time rcParams are the context ones
    return fig


def figure_context_scaling(data: pd.DataFrame) -> Figure:
    """Draw the balanced accuracy over context rows with the spread as a band.

    Parameters
    ----------
    data : DataFrame
        Columns ``level, n_train_rows, mean, low, high, n_draws, main_run``. ``main_run`` is the
        balanced accuracy of the level in the uncapped main run; the D-HI point with one draw is that run.

    Returns
    -------
    Figure
        Rendered context-scaling figure.
    """
    context_sizes = sorted(data["n_train_rows"].unique())
    with style.context():
        fig, ax = plt.subplots(figsize=(style.DOUBLE_COLUMN_WIDTH_IN, CONTEXT_SCALING_FIGURE_HEIGHT_IN))
        for level in LEVEL_ORDER:
            curve = data[data["level"] == level].sort_values("n_train_rows")
            color = style.LEVEL_COLORS[level]
            ax.fill_between(curve["n_train_rows"], curve["low"], curve["high"], color=color, alpha=SPREAD_ALPHA)
            # line has no legend entry
            # markers carry legend and sit above band and line
            ax.plot(curve["n_train_rows"], curve["mean"], color=color)
            ax.plot(
                curve["n_train_rows"],
                curve["mean"],
                marker=CONTEXT_SCALING_MARKER,
                color=color,
                linestyle="none",
                label=level,
                zorder=3,
            )
        main_dhi = data[(data["level"] == "D-HI") & (data["n_draws"] == 1)]
        ax.scatter(
            main_dhi["n_train_rows"],
            main_dhi["mean"],
            marker=CONTEXT_SCALING_MARKER,
            s=CONTEXT_SCALING_MAIN_RUN_MARKER_SIZE,
            color=style.LEVEL_COLORS["D-HI"],
            edgecolor="white",
            linewidth=CONTEXT_SCALING_MAIN_RUN_EDGE_WIDTH,
            zorder=4,
            label=CONTEXT_SCALING_MAIN_RUN_LABEL,
        )
        for level in CONTEXT_SCALING_REFERENCE_LEVELS:
            value = float(data.loc[data["level"] == level, "main_run"].iloc[0])
            color = style.LEVEL_COLORS[level]
            ax.axhline(value, color=color, linestyle=":", linewidth=CONTEXT_SCALING_REFERENCE_WIDTH)
            ax.annotate(
                f"{level} main run {style.format_number(value, style.VALUE_LABEL_DECIMALS)}",
                (context_sizes[-1], value),
                textcoords="offset points",
                xytext=CONTEXT_SCALING_REFERENCE_OFFSET_PT,
                ha="right",
                fontsize=style.BASE_FONT_PT - 2,
                color=color,
            )
        ax.set_xscale("log", base=CONTEXT_SCALING_LOG_BASE)
        ax.set_xticks(context_sizes)
        ax.set_xticklabels(
            [style.format_int(size) for size in context_sizes],
            rotation=CONTEXT_SCALING_TICK_ROTATION,
            ha="right",
        )
        ax.set_xlabel(AXIS_CONTEXT_ROWS)
        ax.set_ylabel(BALANCED_ACCURACY_LABEL)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.canvas.draw()  # render inside the style context so draw-time rcParams are the context ones
    return fig


FIGURES: dict[str, Callable[[pd.DataFrame], Figure]] = {
    METRIC_COMPARISON_STEM: figure_metric_comparison,
    CONFUSION_STEM: figure_confusion_matrices,
    GAP_STEM: figure_generalization_gap,
    MATERIAL_STEM: figure_material_groups,
    ABLATION_STEM: figure_metadata_ablation,
    CONTEXT_SCALING_STEM: figure_context_scaling,
    CONTEXT_SCALING_NO_CE_STEM: figure_context_scaling,
}
