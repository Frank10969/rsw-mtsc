"""Confusion matrix heatmaps."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix

from lib.visualization.common import finish_plot

PERCENT = 100
PAIR_FIGSIZE_IN = (14, 6)


def confusion_row_shares(counts: NDArray[Any]) -> NDArray[np.float64]:
    """Return the row-normalized matrix, with 0 for classes without test cases."""
    with np.errstate(invalid="ignore"):
        shares: NDArray[np.float64] = np.nan_to_num(counts / counts.sum(axis=1, keepdims=True))
    return shares


def confusion_cell_text(counts: NDArray[Any], shares: NDArray[Any]) -> list[list[str]]:
    """Return the share of the true class above the count for each cell.

    Parameters
    ----------
    counts : ndarray of shape (n_classes, n_classes)
        Confusion counts, rows are true classes.
    shares : ndarray of shape (n_classes, n_classes)
        Row shares in [0, 1].

    Returns
    -------
    list of list of str
        Share with one decimal and a space before the percent sign, then the count with thousands
        separators, for example 12.5 % above 1,000.
    """
    return [
        [f"{share * PERCENT:.1f} %\n{count:,.0f}" for count, share in zip(count_row, share_row, strict=True)]
        for count_row, share_row in zip(counts, shares, strict=True)
    ]


def draw_confusion_panel(
    ax: Axes,
    color_values: NDArray[Any],
    cell_text: Sequence[Sequence[str]] | NDArray[Any],
    class_names: list[str],
    vmin: float,
    vmax: float,
    colorbar_label: str,
    cmap: str = "Blues",
    cbar: bool = True,
    cbar_ax: Axes | None = None,
    annot_kws: dict[str, Any] | None = None,
    square: bool = False,
) -> None:
    """Draw one confusion panel as a seaborn heatmap with cell text and no grid.

    Parameters
    ----------
    ax : Axes
        Target axes.
    color_values : ndarray of shape (n_classes, n_classes)
        Values mapped to color, usually row shares.
    cell_text : sequence of sequence of str or ndarray
        Text per cell, same shape as ``color_values``.
    class_names : list of str
        Tick labels for both axes.
    vmin, vmax : float
        Color scale limits.
    colorbar_label : str
        Colorbar label.
    cmap : str, default="Blues"
        Colormap name.
    cbar : bool, default=True
        Whether this panel draws a colorbar.
    cbar_ax : Axes, default=None
        Axes for the colorbar. None lets seaborn take space from ``ax``.
    annot_kws : dict, default=None
        Text properties of the cell text.
    square : bool, default=False
        Whether the cells are square.
    """
    sns.heatmap(
        color_values,
        annot=np.asarray(cell_text),
        fmt="",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=cbar,
        cbar_ax=cbar_ax,
        annot_kws=annot_kws,
        square=square,
        ax=ax,
    )
    colorbar = ax.collections[0].colorbar
    if colorbar is not None:
        colorbar.set_label(colorbar_label)
    # Disable grid lines so heatmap cells stay unobstructed.
    ax.grid(False)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")


def plot_confusion_matrix(
    y_test: NDArray[Any],
    y_pred: NDArray[Any],
    class_names: list[str],
    title_suffix: str = "",
    save_path: str | Path | None = None,
) -> None:
    """Plot absolute and row-normalized confusion matrices side by side.

    Parameters
    ----------
    y_test : ndarray of shape (n_samples,)
        True labels.
    y_pred : ndarray of shape (n_samples,)
        Predicted labels.
    class_names : list of str
        Tick labels, one per label in the sorted union of ``y_test`` and
        ``y_pred``.
    title_suffix : str, default=""
        Appended to both panel titles.
    save_path : str or Path, default=None
        Output file. None shows the figure instead.
    """
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = confusion_row_shares(cm)

    fig, axes = plt.subplots(1, 2, figsize=PAIR_FIGSIZE_IN)

    panels = [
        (cm, "d", "Blues", "Confusion Matrix"),
        (cm_norm, ".2%", "Greens", "Normalized Confusion Matrix"),
    ]
    for ax, (data, fmt, cmap, title) in zip(axes, panels, strict=True):
        sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap, xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(f"{title} {title_suffix}".strip(), fontweight="bold")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")

    finish_plot(fig, save_path)
