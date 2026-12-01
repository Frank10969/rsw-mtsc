"""Confusion matrix heatmaps."""

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix

from lib.visualization.common import finish_plot, whitegrid_style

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
    colour_values: NDArray[Any],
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
    colour_values : ndarray of shape (n_classes, n_classes)
        Values mapped to colour, usually row shares.
    cell_text : sequence of sequence of str or ndarray
        Text per cell, same shape as ``colour_values``.
    class_names : list of str
        Tick labels for both axes.
    vmin, vmax : float
        Colour scale limits.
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
        colour_values,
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
    # The axes still report gridOn after sns.heatmap; the whitegrid lines would cross the matrix.
    ax.grid(False)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")


def plot_confusion_matrix(
    y_test: NDArray[Any],
    y_pred: NDArray[Any],
    class_names: list[str],
    title_suffix: str = "",
    save_path: str | None = None,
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
    save_path : str, default=None
        Output file. None shows the figure instead.
    """
    cm = confusion_matrix(y_test, y_pred)

    with whitegrid_style():
        fig, axes = plt.subplots(1, 2, figsize=PAIR_FIGSIZE_IN)

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[0],
        )
        axes[0].set_title(f"Confusion Matrix {title_suffix}".strip(), fontweight="bold")
        axes[0].set_ylabel("True Label")
        axes[0].set_xlabel("Predicted Label")

        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm_norm = cm.astype("float") / row_sums

        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2%",
            cmap="Greens",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[1],
        )
        axes[1].set_title(f"Normalized Confusion Matrix {title_suffix}".strip(), fontweight="bold")
        axes[1].set_ylabel("True Label")
        axes[1].set_xlabel("Predicted Label")

        finish_plot(fig, save_path)
