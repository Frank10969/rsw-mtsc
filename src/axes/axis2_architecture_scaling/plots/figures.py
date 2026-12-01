"""Axis 2 figures: model comparison bars, heatmaps and per-class recall."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from axes.axis2_architecture_scaling.core.model_groups import ARCHITECTURE_FAMILY
from axes.axis2_architecture_scaling.core.summary_table import EFFECTIVE_BALANCED_ACCURACY_COLUMN
from lib.logging_setup import get_logger
from lib.visualization.common import whitegrid_style
from lib.visualization.paired_scaling import (
    PROBE_MARK,
    probe_cells,
    probe_suffix,
    save_and_keep_open,
    scaling_curve_frame,
)

logger = get_logger(__name__)

PLOTS_DIR = "plots"
HEATMAP_EMPTY_COLOR = "0.85"
COMPARISON_PANELS = (
    (EFFECTIVE_BALANCED_ACCURACY_COLUMN, "Effective Balanced Accuracy"),
    ("test_f1_macro", "Test F1-Macro"),
    ("test_mcc", "Test MCC"),
    ("generalization_gap_f1_macro", "Generalization Gap F1-Macro"),
)
EFFECTIVE_COMPARISON_PANELS = (
    (EFFECTIVE_BALANCED_ACCURACY_COLUMN, "Effective Balanced Accuracy"),
    ("effective_f1_macro", "Effective F1-Macro"),
    ("effective_mcc", "Effective MCC"),
)
HEATMAP_TEXT_LUMINANCE_SWITCH = 0.55
# ITU-R BT.601 luma weights for text contrast.
LUMINANCE_WEIGHTS = (0.299, 0.587, 0.114)
DUAL_HEATMAP_PANELS = (
    ("test_balanced_accuracy", "Raw view"),
    (EFFECTIVE_BALANCED_ACCURACY_COLUMN, "Effective view"),
)
DUAL_COLORBAR_WIDTH_RATIO = 0.05
FAMILY_COLOR = {
    "kernel": "#0072B2",
    "interval": "#D55E00",
    "deep_modern": "#009E73",
    "deep_vanilla": "#CC79A7",
    "in_context": "#E69F00",
    "ensemble": "#56B4E9",
    "floor": "#999999",
    "unknown": "#000000",
}


def draw_metric_grid(
    ax: Axes, metric_table: pd.DataFrame, metric: str, title: str, limits: tuple[float, float] | None = None
):
    """Draw a model by train size heatmap of one metric.

    Parameters
    ----------
    ax : Axes
        Target axes.
    metric_table : DataFrame
        Wide metric table.
    metric : str
        Column to draw.
    title : str
        Panel title.
    limits : tuple of (float, float), default=None
        Color range ``(vmin, vmax)``. None scales to the data.

    Returns
    -------
    image : AxesImage
        The heatmap. Cells without a value show the cell status.
    """
    frame = scaling_curve_frame(metric_table, metric).transpose().sort_index()
    values = np.ma.masked_invalid(frame.to_numpy(dtype=float))
    status_by_cell = {(row["model"], int(row["train_size"])): row["status"] for _, row in metric_table.iterrows()}
    probes = probe_cells(metric_table)
    colormap = plt.get_cmap("viridis").copy()
    colormap.set_bad(HEATMAP_EMPTY_COLOR)

    bounds = {} if limits is None else {"vmin": limits[0], "vmax": limits[1]}
    image = ax.imshow(values, cmap=colormap, aspect="auto", **bounds)
    ax.grid(False)
    ax.set_xticks(range(len(frame.columns)), [f"{int(size):,}" for size in frame.columns])
    ax.set_yticks(range(len(frame.index)), list(frame.index))
    ax.set_xlabel("Train size")
    ax.set_title(title, fontweight="bold")
    for row_index, model in enumerate(frame.index):
        for col_index, size in enumerate(frame.columns):
            value = frame.iloc[row_index, col_index]
            if pd.isna(value):
                label = status_by_cell.get((model, int(size)), "missing")
                ax.text(col_index, row_index, label, ha="center", va="center", fontsize=7, color="black")
            else:
                rgba = image.cmap(image.norm(value))
                luminance = sum(weight * channel for weight, channel in zip(LUMINANCE_WEIGHTS, rgba[:3]))
                colour = "black" if luminance > HEATMAP_TEXT_LUMINANCE_SWITCH else "white"
                mark = probe_suffix(model, size, probes)
                ax.text(col_index, row_index, f"{value:.3f}{mark}", ha="center", va="center", fontsize=8, color=colour)
    return image


def plot_comparison(
    size_table: pd.DataFrame,
    train_size: int,
    save_path: str | Path | None = None,
    *,
    panels: tuple[tuple[str, str], ...] = COMPARISON_PANELS,
    basis: str = "",
    figure_note: str = "",
) -> Figure:
    """Plot one bar panel per metric for all models at one train size.

    Parameters
    ----------
    size_table : DataFrame
        Rows of the metric table for one train size.
    train_size : int
        Train size shown in the title.
    save_path : str or Path, default=None
        Output file. None does not save.
    panels : tuple of (str, str), default=COMPARISON_PANELS
        ``(column, title)`` per panel.
    basis : str, default=""
        Title suffix naming the metric basis.
    figure_note : str, default=""
        Optional provenance note stamped below the figure.

    Returns
    -------
    fig : Figure
    """
    models = size_table["model"].tolist()
    x = np.arange(len(models))
    colors = family_colors(models)
    with whitegrid_style():
        fig, axes = plt.subplots(1, len(panels), figsize=(20, 5))
        for ax, (key, label) in zip(axes, panels):
            values = size_table[key].tolist()
            heights = [0.0 if pd.isna(v) else v for v in values]
            ax.bar(x, heights, color=colors)
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=30, ha="right")
            ax.set_title(label, fontweight="bold")
            for position, value in zip(x, values):
                text = "n/a" if pd.isna(value) else f"{value:.3f}"
                va = "top" if not pd.isna(value) and value < 0 else "bottom"
                ax.text(position, 0.0 if pd.isna(value) else value, text, ha="center", va=va, fontsize=8)
        legend_colors: dict[str, str] = {}
        for model, color in zip(models, colors):
            legend_colors.setdefault(ARCHITECTURE_FAMILY.get(model, "unknown"), color)
        handles = [Patch(facecolor=color, label=family) for family, color in legend_colors.items()]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
        title = f"Axis 2 model comparison (train n={train_size})"
        fig.suptitle(f"{title}: {basis}" if basis else title, fontweight="bold")
        return save_and_keep_open(fig, save_path, figure_note=figure_note)


@dataclass(frozen=True)
class FigureSpec:
    """One aggregate figure.

    Parameters
    ----------
    name : str
        File stem. Contains ``{size}`` when ``per_size`` is set.
    draw : callable
        Takes the metric table and save path, returns the figure.
    per_size : bool, default=False
        Draw once per train size on that size's rows.
    """

    name: str
    draw: Callable[[pd.DataFrame, Path], Figure]
    per_size: bool = False


def figure_registry(figure_note: str = "") -> list[FigureSpec]:
    """Return the figures written for every run."""
    return [
        FigureSpec(
            "comparison_f1_mcc_generalization_gap_n{size}",
            lambda table, path: plot_comparison(
                table, int(table["train_size"].iloc[0]), path, figure_note=figure_note
            ),
            per_size=True,
        ),
        FigureSpec(
            "comparison_f1_mcc_effective_n{size}",
            lambda table, path: plot_comparison(
                table,
                int(table["train_size"].iloc[0]),
                path,
                panels=EFFECTIVE_COMPARISON_PANELS,
                basis="posthoc",
                figure_note=figure_note,
            ),
            per_size=True,
        ),
        FigureSpec(
            "dual_heatmap_raw_vs_effective",
            (lambda table, path: plot_dual_heatmap(table, path, figure_note=figure_note))
            if figure_note
            else plot_dual_heatmap,
        ),
        FigureSpec(
            "class_recall_matrix",
            (lambda table, path: plot_class_recall_matrix(table, path, figure_note=figure_note))
            if figure_note
            else plot_class_recall_matrix,
        ),
    ]


def plot_dual_heatmap(
    metric_table: pd.DataFrame, save_path: str | Path | None = None, *, figure_note: str = ""
) -> Figure:
    """Plot raw and effective balanced accuracy heatmaps on one color scale."""
    with whitegrid_style():
        fig = plt.figure(figsize=(14, 6))
        grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, DUAL_COLORBAR_WIDTH_RATIO))
        first = fig.add_subplot(grid[0, 0])
        axes = [first, fig.add_subplot(grid[0, 1], sharey=first)]
        axes[1].tick_params(labelleft=False)
        values = pd.concat([metric_table[m] for m, _ in DUAL_HEATMAP_PANELS if m in metric_table.columns])
        limits = (float(values.min()), float(values.max())) if not values.dropna().empty else (0.0, 1.0)
        image = None
        for ax, (metric, title) in zip(axes, DUAL_HEATMAP_PANELS):
            image = draw_metric_grid(ax, metric_table, metric, title, limits=limits)
        if image is not None:
            colorbar_ax = fig.add_subplot(grid[0, 2], label="<colorbar>")
            fig.colorbar(image, cax=colorbar_ax, label="balanced accuracy")
        fig.suptitle("Axis 2: raw vs. effective balanced accuracy", fontweight="bold")
        return save_and_keep_open(fig, save_path, figure_note=figure_note)


def plot_class_recall_matrix(
    metric_table: pd.DataFrame, save_path: str | Path | None = None, *, figure_note: str = ""
) -> Figure:
    """Plot per-class recall heatmaps, one panel per train size."""
    sizes = sorted(metric_table["train_size"].unique())
    recall_columns = sorted(column for column in metric_table.columns if column.startswith("recall_"))
    models = list(dict.fromkeys(metric_table["model"]))
    with whitegrid_style():
        fig, axes = plt.subplots(
            1, max(1, len(sizes)), figsize=(6 * max(1, len(sizes)), 5), squeeze=False, sharey=True
        )
        probes = probe_cells(metric_table)
        for ax, size in zip(axes[0], sizes):
            rows = metric_table[metric_table["train_size"] == size].set_index("model").reindex(models)
            grid = rows[recall_columns] if recall_columns else pd.DataFrame(index=rows.index)
            if grid.empty or grid.isna().all().all():
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"n={size}")
                continue
            image = ax.imshow(grid.values.astype(float), cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
            ax.grid(False)
            ax.set_xticks(np.arange(len(recall_columns)))
            ax.set_xticklabels([column.removeprefix("recall_") for column in recall_columns], rotation=30, ha="right")
            ax.set_yticks(np.arange(len(grid.index)), list(grid.index))
            write_cell_values(ax, grid, image, {model for model, probe_size in probes if probe_size == size})
            ax.set_title(f"n={size}", fontweight="bold")
        for ax in axes[0][1:]:
            ax.tick_params(labelleft=False)
        fig.suptitle("Axis 2 per-class recall", fontweight="bold")
        return save_and_keep_open(fig, save_path, figure_note=figure_note)


def write_cell_values(ax: Axes, grid: pd.DataFrame, image, marked_rows: Iterable[str] = ()) -> None:
    """Write each heatmap value in contrasting text, with probe marks on rows."""
    marked = set(marked_rows)
    for row in range(grid.shape[0]):
        for column_index in range(grid.shape[1]):
            value = float(grid.iloc[row, column_index])
            if pd.isna(value):
                ax.text(column_index, row, "n/a", ha="center", va="center", fontsize=7, color="black")
                continue
            rgba = image.cmap(image.norm(value))
            luminance = sum(weight * channel for weight, channel in zip(LUMINANCE_WEIGHTS, rgba[:3]))
            colour = "black" if luminance > HEATMAP_TEXT_LUMINANCE_SWITCH else "white"
            mark = PROBE_MARK if grid.index[row] in marked else ""
            ax.text(column_index, row, f"{value:.3f}{mark}", ha="center", va="center", fontsize=7, color=colour)


def family_colors(models: list[str]) -> list[str]:
    """Return the architecture family color of each model."""
    return [FAMILY_COLOR[ARCHITECTURE_FAMILY.get(model, "unknown")] for model in models]


def write_aggregate_plots(metric_table: pd.DataFrame, run_dir: Path, figure_note: str = "") -> None:
    """Draw all registered figures into the run's plot folder and log failures."""
    plots_dir = run_dir / PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)
    for spec in figure_registry(figure_note):
        for filtered, name in figure_tasks(spec, metric_table):
            logger.info("figure %s drawing", name)
            started = time.perf_counter()
            try:
                plt.close(spec.draw(filtered, plots_dir / f"{name}.png"))
            except Exception as exc:
                plt.close("all")
                logger.warning("figure %s failed: %s", name, exc, exc_info=True)
                continue
            logger.info("figure %s written in %.1fs", name, time.perf_counter() - started)


def figure_tasks(spec: FigureSpec, metric_table: pd.DataFrame) -> list[tuple[pd.DataFrame, str]]:
    """Return ``(table, file_stem)`` pairs to draw for one figure."""
    if not spec.per_size:
        return [(metric_table, spec.name)]
    return [(group, spec.name.format(size=int(size))) for size, group in metric_table.groupby("train_size")]
