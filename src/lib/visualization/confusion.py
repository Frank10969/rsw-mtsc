"""Confusion matrix heatmaps."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix

from lib.visualization.common import finish_plot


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
        Output file; None shows the figure instead.
    """
    cm = confusion_matrix(y_test, y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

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
