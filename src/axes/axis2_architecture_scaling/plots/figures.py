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

from axes.axis2_architecture_scaling.core.summary_table import EFFECTIVE_BALANCED_ACCURACY_COLUMN
from lib.logging_setup import get_logger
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
    ("effective_generalization_gap_f1_macro", "Effective Generalization Gap F1-Macro"),
)
HEATMAP_TEXT_LUMINANCE_SWITCH = 0.55
LUMINANCE_WEIGHTS = (0.299, 0.587, 0.114)
DUAL_HEATMAP_PANELS = (
    ("test_balanced_accuracy", "Raw view"),
    (EFFECTIVE_BALANCED_ACCURACY_COLUMN, "Effective view"),
)
DUAL_COLORBAR_WIDTH_RATIO = 0.05


def draw_metric_grid(
    ax: Axes, metric_table: pd.DataFrame, metric: str, title: str, limits: tuple[float, float] | None = None
):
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
                luminance = sum(w * c for w, c in zip(LUMINANCE_WEIGHTS, rgba[:3]))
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
) -> Figure:
    models = size_table["model"].tolist()
    x = np.arange(len(models))
    colors = family_colors(models)
    fig, axes = plt.subplots(1, len(panels), figsize=(20, 5))
    for ax, (key, label) in zip(axes, panels):
        values = size_table[key].tolist()
        heights = [0.0 if pd.isna(v) else v for v in values]
        ax.bar(x, heights, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_title(label, fontweight="bold")
        for xi, value in zip(x, values):
            text = "n/a" if pd.isna(value) else f"{value:.3f}"
            va = "top" if not pd.isna(value) and value < 0 else "bottom"
            ax.text(xi, 0.0 if pd.isna(value) else value, text, ha="center", va=va, fontsize=8)
    legend_colors: dict[str, str] = {}
    for model, color in zip(models, colors):
        legend_colors.setdefault(ARCHITECTURE_FAMILY.get(model, "unknown"), color)
    handles = [Patch(facecolor=color, label=family) for family, color in legend_colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    title = f"Axis 2 model comparison (train n={train_size})"
    fig.suptitle(f"{title} — {basis}" if basis else title, fontweight="bold")
    return save_and_keep_open(fig, save_path)


@dataclass(frozen=True)
class FigureSpec:
    name: str
    draw: Callable[[pd.DataFrame, Path], Figure]
    per_size: bool = False


def figure_registry() -> list[FigureSpec]:
    return [
        FigureSpec(
            "comparison_f1_mcc_generalization_gap_n{size}",
            lambda table, path: plot_comparison(table, int(table["train_size"].iloc[0]), path),
            per_size=True,
        ),
        FigureSpec(
            "comparison_f1_mcc_generalization_gap_effective_n{size}",
            lambda table, path: plot_comparison(
                table,
                int(table["train_size"].iloc[0]),
                path,
                panels=EFFECTIVE_COMPARISON_PANELS,
                basis="all panels posthoc-based (raw fallback for models without a posthoc stage)",
            ),
            per_size=True,
        ),
        FigureSpec("dual_heatmap_raw_vs_effective", plot_dual_heatmap),
        FigureSpec("class_recall_matrix", plot_class_recall_matrix),
    ]


def plot_dual_heatmap(metric_table: pd.DataFrame, save_path: str | Path | None = None) -> Figure:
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
        fig.colorbar(image, cax=colorbar_ax, label="balanced accuracy (shared scale)")
    fig.suptitle("Axis 2: raw vs. effective balanced accuracy", fontweight="bold")
    return save_and_keep_open(fig, save_path)


def plot_class_recall_matrix(metric_table: pd.DataFrame, save_path: str | Path | None = None) -> Figure:
    sizes = sorted(metric_table["train_size"].unique())
    recall_columns = sorted(c for c in metric_table.columns if c.startswith("recall_"))
    models = list(dict.fromkeys(metric_table["model"]))
    fig, axes = plt.subplots(1, max(1, len(sizes)), figsize=(6 * max(1, len(sizes)), 5), squeeze=False, sharey=True)
    probes = probe_cells(metric_table)
    for ax, size in zip(axes[0], sizes):
        rows = metric_table[metric_table["train_size"] == size].set_index("model").reindex(models)
        grid = rows[recall_columns] if recall_columns else pd.DataFrame(index=rows.index)
        if grid.empty or grid.isna().all().all():
            ax.text(0.5, 0.5, "no per-class recalls", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"n={size}")
            continue
        image = ax.imshow(grid.values.astype(float), cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax.grid(False)
        ax.set_xticks(np.arange(len(recall_columns)))
        ax.set_xticklabels([c.removeprefix("recall_") for c in recall_columns], rotation=30, ha="right")
        ax.set_yticks(np.arange(len(grid.index)), list(grid.index))
        write_cell_values(ax, grid, image, {model for model, probe_size in probes if probe_size == size})
        ax.set_title(f"n={size}", fontweight="bold")
    for ax in axes[0][1:]:
        ax.tick_params(labelleft=False)
    fig.suptitle("Axis 2 per-class recall (the primary metric is a mean over these)", fontweight="bold")
    return save_and_keep_open(fig, save_path)


def write_cell_values(ax: Axes, grid: pd.DataFrame, image, marked_rows: Iterable[str] = ()) -> None:
    marked = set(marked_rows)
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            value = float(grid.iloc[row, col])
            if pd.isna(value):
                ax.text(col, row, "n/a", ha="center", va="center", fontsize=7, color="black")
                continue
            rgba = image.cmap(image.norm(value))
            luminance = sum(w * c for w, c in zip(LUMINANCE_WEIGHTS, rgba[:3]))
            colour = "black" if luminance > HEATMAP_TEXT_LUMINANCE_SWITCH else "white"
            mark = PROBE_MARK if grid.index[row] in marked else ""
            ax.text(col, row, f"{value:.3f}{mark}", ha="center", va="center", fontsize=7, color=colour)


ARCHITECTURE_FAMILY = {
    "minirocket": "kernel",
    "quant": "interval",
    "litemv": "deep (modern)",
    "fcnn": "deep (vanilla)",
    "tabpfn_icl": "in-context",
    "hybrid": "ensemble",
    "baseline_majority": "floor",
    "baseline_point": "floor",
}


FAMILY_COLOR = {
    "kernel": "#0072B2",
    "interval": "#D55E00",
    "deep (modern)": "#009E73",
    "deep (vanilla)": "#CC79A7",
    "in-context": "#E69F00",
    "ensemble": "#56B4E9",
    "floor": "#999999",
    "unknown": "#000000",
}


def family_colors(models: list[str]) -> list[str]:
    return [FAMILY_COLOR[ARCHITECTURE_FAMILY.get(model, "unknown")] for model in models]


def write_aggregate_plots(metric_table: pd.DataFrame, run_dir: Path) -> None:
    plots_dir = run_dir / PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)
    for spec in figure_registry():
        for filtered, name in figure_tasks(spec, metric_table):
            logger.info("figure %s drawing", name)
            started = time.perf_counter()
            try:
                plt.close(spec.draw(filtered, plots_dir / f"{name}.png"))
            except Exception as exc:
                plt.close("all")
                logger.warning("figure %s failed, continuing: %s", name, exc, exc_info=True)
                continue
            logger.info("figure %s written in %.1fs", name, time.perf_counter() - started)


def figure_tasks(spec: FigureSpec, metric_table: pd.DataFrame) -> list[tuple[pd.DataFrame, str]]:
    if not spec.per_size:
        return [(metric_table, spec.name)]
    return [(group, spec.name.format(size=int(size))) for size, group in metric_table.groupby("train_size")]
