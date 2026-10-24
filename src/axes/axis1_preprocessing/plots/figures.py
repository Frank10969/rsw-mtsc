from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lib.constants import DEFAULT_DPI
from lib.logging_setup import get_logger
from lib.visualization.common import finish_plot
from lib.visualization.confusion import plot_confusion_matrix

logger = get_logger(__name__)


def class_palette(class_names: list[str]) -> dict[str, tuple | str]:
    cmap = plt.get_cmap("tab10")
    return {name: cmap(i % cmap.N) for i, name in enumerate(class_names)}


def plot_pipeline_confusion(y_test: np.ndarray, y_pred: np.ndarray, class_names: list[str], save_path: Path) -> None:
    plot_confusion_matrix(y_test, y_pred, class_names, title_suffix=save_path.parent.name, save_path=str(save_path))


def plot_overview(results: list[dict], train_size: int, save_path: Path) -> None:
    pipelines = [r["pipeline"] for r in results]
    panels = [
        ("test_f1_macro", "Test F1-Macro"),
        ("test_mcc", "Test MCC"),
        ("generalization_gap_f1_macro", "Generalization Gap F1-Macro"),
    ]
    x = np.arange(len(pipelines))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (key, label) in zip(axes, panels):
        values = [r[key] for r in results]
        errors = [r.get(f"{key}_std", 0.0) for r in results]
        ax.bar(x, values, yerr=errors, capsize=3, color="steelblue")
        ax.set_xticks(x)
        ax.set_xticklabels(pipelines, rotation=30, ha="right")
        ax.set_title(label, fontweight="bold")
        for position, value in zip(x, values):
            ax.text(position, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"Preprocessing pipelines x MiniROCKET (train n={train_size})", fontweight="bold")
    finish_plot(fig, str(save_path))


def save_upset(save_path: Path) -> None:
    plt.savefig(str(save_path), dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close("all")


def case_membership(predictions: dict[str, np.ndarray], y_test: np.ndarray) -> pd.DataFrame:
    y_test = np.asarray(y_test)
    return pd.DataFrame({pipeline_id: np.asarray(pred) != y_test for pipeline_id, pred in predictions.items()})


def plot_case_upset(
    predictions: dict[str, np.ndarray], y_test: np.ndarray, class_names: list[str], save_path: Path
) -> None:
    from upsetplot import UpSet

    membership = case_membership(predictions, y_test)
    membership = membership[membership.any(axis=1)]
    if membership.empty:
        logger.info("No misclassified cases; skipping case UpSet.")
        return
    pipeline_columns = list(membership.columns)
    frame = membership.copy()
    frame["true_class"] = [class_names[int(class_code)] for class_code in np.asarray(y_test)[membership.index]]
    upset = UpSet(
        frame.set_index(pipeline_columns),
        sort_by="cardinality",
        show_counts=True,
    )
    upset.add_stacked_bars(by="true_class", colors=class_palette(class_names), title="True class")
    upset.plot()
    plt.suptitle(
        f"Misclassified cases per pipeline combination ({len(membership)} of {len(y_test)})",
        y=1.05,
        fontsize=11,
    )
    save_upset(save_path)


def plot_point_upset(
    predictions: dict[str, np.ndarray],
    y_test: np.ndarray,
    points_test: np.ndarray,
    class_names: list[str],
    save_path: Path,
) -> None:
    from upsetplot import UpSet

    y_test = np.asarray(y_test)
    points = np.asarray(points_test).astype(str)
    point_to_index: dict[str, list[int]] = {}
    for i, p in enumerate(points):
        point_to_index.setdefault(p, []).append(i)

    rows = {}
    for pipeline_id, pred in predictions.items():
        wrong = np.asarray(pred) != y_test
        rows[pipeline_id] = {p: bool(wrong[index].any()) for p, index in point_to_index.items()}
    membership = pd.DataFrame(rows)
    membership = membership[membership.any(axis=1)]
    if membership.empty:
        logger.info("No misclassified points; skipping point UpSet.")
        return

    pipeline_columns = list(membership.columns)
    dominant = {p: Counter(y_test[index]).most_common(1)[0][0] for p, index in point_to_index.items()}
    frame = membership.copy()
    frame["true_class"] = [class_names[int(dominant[p])] for p in membership.index]
    upset = UpSet(
        frame.set_index(pipeline_columns),
        sort_by="cardinality",
        show_counts=True,
    )
    upset.add_stacked_bars(by="true_class", colors=class_palette(class_names), title="True class (point mode)")
    upset.plot()
    plt.suptitle(
        f"Welding points with misclassifications per pipeline combination ({len(membership)} points)",
        y=1.05,
        fontsize=11,
    )
    save_upset(save_path)


def plot_pipeline(y_test: np.ndarray, y_pred: np.ndarray, class_names: list[str], pipeline_dir: Path) -> None:
    plot_pipeline_confusion(y_test, y_pred, class_names, pipeline_dir / "confusion_matrix.png")


def plot_cross_pipeline(
    predictions: dict[str, np.ndarray],
    y_test: np.ndarray,
    point_test: np.ndarray,
    results: list[dict],
    train_size: int,
    class_names: list[str],
    size_dir: Path,
) -> None:
    plot_case_upset(predictions, y_test, class_names, size_dir / "upset_cases.png")
    plot_point_upset(predictions, y_test, point_test, class_names, size_dir / "upset_points.png")
    plot_overview(results, train_size, size_dir / "comparison_f1_mcc_generalization_gap.png")
