from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.text import Annotation

from axes.axis3_heterogeneity.plots.figures import FIGURES

LEVELS = ("D-HI", "D-M", "D-LO")
METRICS = ("balanced_accuracy", "f1_macro", "mcc")
CLASSES = ["OK", "Burnt Spot", "Critical Error"]
SCOPES = ("all", "ahss", "conv_steel", "phs")


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    yield
    plt.close("all")


def label_values(ax: Any) -> list[float]:
    return [
        float(text.get_text()) for text in ax.texts if isinstance(text, Annotation) and text.get_text()[0].isdigit()
    ]


def comparison_data() -> pd.DataFrame:
    rows = [
        {"level": level, "metric": metric, "value": 0.5 + 0.125 * i + 0.05 * j, "baseline_point": 0.25 + 0.5 * j}
        for j, metric in enumerate(METRICS)
        for i, level in enumerate(LEVELS)
    ]
    return pd.DataFrame(rows)


def confusion_data() -> pd.DataFrame:
    rows = [
        {
            "level": level,
            "n_partitions": 1 + 2 * k,
            "balanced_accuracy": 0.5 + 0.125 * k,
            "true_class": true_class,
            "predicted_class": predicted,
            "count": 1 + i + j,
            "row_share": 0.25 * (1 + j),
        }
        for k, level in enumerate(LEVELS)
        for i, true_class in enumerate(CLASSES)
        for j, predicted in enumerate(CLASSES)
    ]
    return pd.DataFrame(rows)


def gap_data() -> pd.DataFrame:
    rows = [
        {"level": level, "metric": metric, "test": 0.5 + 0.125 * i, "train": 0.875, "gap": 0.375 - 0.125 * i}
        for metric in METRICS
        for i, level in enumerate(LEVELS)
    ]
    return pd.DataFrame(rows)


MATERIAL_VALUES = {
    "all": (0.875, 0.75, 0.5),
    "ahss": (0.5, 0.499, 0.25),
    "conv_steel": (0.5, 0.499, 0.493),
    "phs": (0.5, 0.499, 0.498),
}


def material_data(values: dict[str, tuple[float, float, float]] = MATERIAL_VALUES) -> pd.DataFrame:
    rows = [
        {"scope": scope, "level": level, "balanced_accuracy": values[scope][i]}
        for scope in SCOPES
        for i, level in enumerate(LEVELS)
    ]
    return pd.DataFrame(rows)


def ablation_data() -> pd.DataFrame:
    rows = [
        {
            "level": level,
            "feature_space": space,
            "n_features": n_features,
            "balanced_accuracy": 0.5 + 0.125 * i + shift,
        }
        for space, n_features, shift in (("full", 70, 0.0), ("catch22", 66, -0.05))
        for i, level in enumerate(LEVELS)
    ]
    return pd.DataFrame(rows)


def scaling_data() -> pd.DataFrame:
    rows = [
        {
            "level": level,
            "n_train_rows": size,
            "mean": 0.5 + 0.05 * j,
            "low": 0.375,
            "high": 0.625,
            "n_draws": 1 if level == "D-HI" and size == 2**10 else 3,
            "main_run": 0.5 + 0.125 * i,
        }
        for i, level in enumerate(LEVELS)
        for j, size in enumerate((2**8, 2**9, 2**10))
    ]
    return pd.DataFrame(rows)


def test_figure_table_names_the_six_figures_in_order() -> None:
    assert list(FIGURES) == [
        "metric_comparison_levels",
        "confusion_matrices_levels",
        "generalization_gap_levels",
        "material_groups",
        "metadata_ablation",
        "context_scaling",
        "context_scaling_no_ce",
    ]
    assert FIGURES["context_scaling"] is FIGURES["context_scaling_no_ce"]


def test_metric_comparison_draws_one_bar_panel_per_metric_with_the_baseline_note() -> None:
    fig = FIGURES["metric_comparison_levels"](comparison_data())

    assert [ax.get_title() for ax in fig.axes] == ["Balanced Accuracy", "F1-Macro", "MCC"]
    for ax in fig.axes:
        assert [text.get_text() for text in ax.get_xticklabels()] == list(LEVELS)
        assert ax.get_xlabel() == "Heterogeneity level"
        assert len(ax.patches) == len(LEVELS)
    assert [patch.get_height() for patch in fig.axes[1].patches] == pytest.approx([0.55, 0.675, 0.8])
    notes = [ax.texts[-1].get_text() for ax in fig.axes]
    assert [note.split("\n")[1].split(" ")[0] for note in notes] == [f"{value:.4f}" for value in (0.25, 0.75, 1.25)]
    assert [note.split(" ")[-1] for note in notes] == [
        "\N{DOWNWARDS ARROW}",
        "\N{DOWNWARDS ARROW}",
        "\N{DOWNWARDS ARROW}",
    ]
    assert label_values(fig.axes[0]) == [0.5, 0.625, 0.75]


def test_confusion_figure_has_one_panel_per_level_and_one_colorbar() -> None:
    fig = FIGURES["confusion_matrices_levels"](confusion_data())

    assert tuple(fig.get_size_inches()) == (7.2, 3.3)
    colorbar, *panels = fig.axes
    assert colorbar.get_title() == ""
    assert [ax.get_title().split("\n")[0] for ax in panels] == ["D-HI (1 model)", "D-M (3 models)", "D-LO (5 models)"]
    assert [ax.get_title().split("\n")[1].split(" ")[-1] for ax in panels] == [
        f"{value:.4f}" for value in (0.5, 0.625, 0.75)
    ]
    assert [ax.get_xlabel() for ax in panels] == ["Predicted class"] * 3
    assert [ax.get_ylabel() for ax in panels] == ["True class", "", ""]
    assert [text.get_text() for text in panels[0].get_yticklabels()] == CLASSES
    assert [text.get_text() for text in panels[1].get_yticklabels()] == ["", "", ""]
    assert [text.get_text() for text in panels[0].get_xticklabels()] == CLASSES
    assert [len(ax.texts) for ax in panels] == [9, 9, 9]
    assert panels[0].texts[0].get_text() == "25.0 %\n1"
    assert panels[-1].get_position().y0 == pytest.approx(colorbar.get_position().y0)
    assert panels[-1].get_position().height == pytest.approx(colorbar.get_position().height)


def test_generalization_gap_labels_test_train_and_gap_of_every_level() -> None:
    fig = FIGURES["generalization_gap_levels"](gap_data())

    assert [ax.get_title() for ax in fig.axes] == ["Balanced Accuracy", "F1-Macro", "MCC"]
    for ax in fig.axes:
        assert len(ax.patches) == 2 * len(LEVELS)
        assert label_values(ax) == [0.5, 0.625, 0.75, 0.875, 0.875, 0.875]
        assert [text.get_text() for text in ax.texts if text.get_text().startswith("+")] == [
            f"{value:+.4f}" for value in (0.375, 0.25, 0.125)
        ]
        assert [text.get_text() for text in ax.get_xticklabels()] == list(LEVELS)
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["Test", "Train"]


def material_offsets(values: dict[str, tuple[float, float, float]]) -> dict[str, list[int]]:
    fig = FIGURES["material_groups"](material_data(values))
    annotations = [text for text in fig.axes[0].texts if isinstance(text, Annotation)]
    assert len(annotations) == len(LEVELS) * len(SCOPES)
    return {
        level: [int(annotations[i * len(SCOPES) + column].xyann[1]) for column in range(len(SCOPES))]
        for i, level in enumerate(LEVELS)
    }


def test_material_figure_places_each_label_above_below_or_stacked_by_collision() -> None:
    offsets = material_offsets(MATERIAL_VALUES)

    assert offsets == {
        "D-HI": [6, 6, 6, 6],
        "D-M": [6, -6, -6, -6],
        "D-LO": [6, 6, -6, -15],
    }


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        ((0.004, 0.0, 0.0), [6, 6, -6]),
        ((0.009, 0.008, 0.0), [6, -6, 6]),
        ((0.5, 0.499, 0.493), [6, -6, -6]),
        ((0.5, 0.499, 0.491), [6, -6, 6]),
        ((0.5, 0.5, 0.5), [6, -6, -15]),
    ],
)
def test_label_offsets_at_the_collision_thresholds(column: tuple[float, float, float], expected: list[int]) -> None:
    values = dict.fromkeys(SCOPES, (0.875, 0.75, 0.5))
    values["ahss"] = column

    offsets = material_offsets(values)

    assert [offsets[level][1] for level in LEVELS] == expected


def test_material_figure_lines_and_axis_text() -> None:
    fig = FIGURES["material_groups"](material_data())

    (ax,) = fig.axes
    assert [text.get_text() for text in ax.get_xticklabels()] == ["aggregated", "AHSS", "conventional steel", "PHS"]
    assert ax.get_xlabel() == "Material group"
    assert ax.get_ylabel() == "Balanced Accuracy"
    assert [line.get_label() for line in ax.lines[:3]] == list(LEVELS)
    assert list(ax.lines[0].get_ydata()) == [0.875, 0.5, 0.5, 0.5]
    assert ax.get_legend().get_title().get_text() == "Heterogeneity level"
    assert ax.get_xlim() == (-0.35, 3.5)


def test_ablation_figure_draws_both_feature_spaces_per_level() -> None:
    fig = FIGURES["metadata_ablation"](ablation_data())

    (ax,) = fig.axes
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "all features (70 columns)",
        "Catch22 only (66 columns)",
    ]
    assert [text.get_text() for text in ax.get_xticklabels()] == list(LEVELS)
    assert [patch.get_height() for patch in ax.patches] == pytest.approx([0.5, 0.625, 0.75, 0.45, 0.575, 0.7])
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Heterogeneity level", "Balanced Accuracy")


def test_context_scaling_draws_curves_main_run_point_and_reference_lines() -> None:
    fig = FIGURES["context_scaling"](scaling_data())

    (ax,) = fig.axes
    assert ax.get_xscale() == "log"
    assert [text.get_text() for text in ax.get_xticklabels()] == ["256", "512", "1,024"]
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [*LEVELS, "D-HI main run (one draw)"]
    assert [text.get_text() for text in ax.texts] == [f"D-M main run {0.625:.4f}", f"D-LO main run {0.75:.4f}"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Context rows per model", "Balanced Accuracy")
    assert len(ax.collections) == len(LEVELS) + 1
    scatter = ax.collections[-1]
    assert [tuple(offset) for offset in scatter.get_offsets()] == pytest.approx([(2**10, 0.6)])
