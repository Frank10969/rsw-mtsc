from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from matplotlib.text import Annotation

from axes.axis2_architecture_scaling.core.prior_correction import PRIOR_LINE_ORDER
from axes.axis2_architecture_scaling.plots import result_figures as rf
from lib.visualization import style

SIZES = rf.SIZES
LARGEST = SIZES[-1]
ARCHITECTURES = rf.ARCHITECTURES
REFERENCES = rf.REFERENCES
METRICS = rf.METRICS
AXIS_TRAINING_SIZE = "Training welds (log\N{SUBSCRIPT ONE}\N{SUBSCRIPT ZERO} axis)"
SIZE_POWERS = ["$10^4$", "$10^5$", "$10^6$"]
PRIOR_STYLES = {
    "tabpfn_raw": ("TabPFN raw", style.ARCHITECTURE_COLORS["tabpfn_icl"], "o", "-"),
    "tabpfn_prior": ("TabPFN with prior adjustment", style.ARCHITECTURE_COLORS["tabpfn_icl"], "s", ":"),
    "xgb_raw": ("XGBoost unweighted", style.OKABE_ITO_ORANGE, "o", "-"),
    "xgb_balanced": ("XGBoost balanced (training weights)", style.OKABE_ITO_ORANGE, "^", "--"),
    "xgb_prior": ("XGBoost unweighted + prior adjustment", style.OKABE_ITO_ORANGE, "s", ":"),
}
SUBSET_STYLES = {
    "metadata_only": ("Metadata only", style.OKABE_ITO_BLUE),
    "catch22_only": ("Catch22 only", style.OKABE_ITO_VERMILLION),
    "all": ("Metadata and Catch22", style.OKABE_ITO_GREEN),
}


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    yield
    plt.close("all")


def metric_value(model_index: int, size_index: int, metric_index: int) -> float:
    return 0.125 * (1 + (model_index + size_index + metric_index) % 6)


def training_size_table() -> pd.DataFrame:
    rows = []
    for model_index, model in enumerate([*ARCHITECTURES, *REFERENCES]):
        for size_index, size in enumerate(SIZES):
            status = "ok"
            if model == "litemv" and size == LARGEST:
                status = "oom"
            if model == "fcnn" and size == LARGEST:
                status = "timeout"
            row: dict[str, Any] = {
                "model": model,
                "train_size": size,
                "status": status,
                "probe": model == "tabpfn_icl" and size == LARGEST,
            }
            for metric_index, metric in enumerate(METRICS):
                row[metric] = metric_value(model_index, size_index, metric_index) if status == "ok" else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def lines_of_color(ax: Any, color: str) -> list[Any]:
    return [line for line in ax.lines if to_rgba(line.get_color()) == to_rgba(color)]


def balanced_accuracy(table: pd.DataFrame, model: str, size: int) -> float:
    rows = table[(table["model"] == model) & (table["train_size"] == size)]
    return float(rows["balanced_accuracy"].iloc[0])


def test_training_size_figure_has_one_log_panel_per_metric() -> None:
    fig = rf.draw_training_size_metrics(training_size_table())

    assert len(fig.axes) == len(METRICS)
    assert [ax.get_ylabel() for ax in fig.axes] == [style.METRIC_LABELS[metric] for metric in METRICS]
    for ax in fig.axes:
        assert ax.get_xscale() == "log"
        assert list(ax.get_xticks()) == list(SIZES)
        assert [label.get_text() for label in ax.get_xticklabels()] == [style.format_int(size) for size in SIZES]
        assert len(ax.xaxis.get_minorticklocs()) == 0
        assert ax.get_xlim() == (SIZES[0] / 2, LARGEST * 9)
        assert ax.get_xlabel() == AXIS_TRAINING_SIZE


def test_training_size_figure_connects_only_neighboring_runs_and_marks_every_cell() -> None:
    table = training_size_table()

    fig = rf.draw_training_size_metrics(table)

    ax = fig.axes[0]
    minirocket = lines_of_color(ax, style.ARCHITECTURE_COLORS["minirocket"])
    curve = [line for line in minirocket if len(line.get_xdata()) > 1]
    marks = [line for line in minirocket if len(line.get_xdata()) == 1]
    assert [list(line.get_xdata()) for line in curve] == [list(SIZES)]
    assert list(curve[0].get_ydata()) == [balanced_accuracy(table, "minirocket", size) for size in SIZES]
    assert [line.get_marker() for line in marks] == [style.ARCHITECTURE_MARKERS["minirocket"]] * len(SIZES)
    probe_lines = lines_of_color(ax, style.ARCHITECTURE_COLORS["tabpfn_icl"])
    probe_curve = [line for line in probe_lines if len(line.get_xdata()) > 1]
    assert [list(line.get_xdata()) for line in probe_curve] == [list(SIZES[:-1])]
    failed = lines_of_color(ax, style.ARCHITECTURE_COLORS["litemv"])
    assert [list(line.get_xdata()) for line in failed if len(line.get_xdata()) == 1] == [[size] for size in SIZES[:-1]]


def test_training_size_figure_draws_the_baselines_with_their_own_styles() -> None:
    table = training_size_table()

    fig = rf.draw_training_size_metrics(table)

    grey = lines_of_color(fig.axes[0], style.REFERENCE_COLOR)
    majority = [line for line in grey if line.get_linestyle() == ":"]
    point = [line for line in grey if line.get_linestyle() == "--"]
    assert len(majority) == 1
    assert list(majority[0].get_ydata()) == [balanced_accuracy(table, "baseline_majority", LARGEST)] * 2
    assert majority[0].get_marker() == "None"
    assert len(point) == 1
    assert list(point[0].get_xdata()) == list(SIZES)
    assert list(point[0].get_ydata()) == [balanced_accuracy(table, "baseline_point", size) for size in SIZES]
    assert point[0].get_marker() == "o"
    assert point[0].get_markersize() == 3


def test_training_size_figure_labels_the_end_values_in_one_column() -> None:
    table = training_size_table()
    ok = table[table["status"] == "ok"]

    fig = rf.draw_training_size_metrics(table)

    ends = [text for text in fig.axes[0].texts if isinstance(text, Annotation)]
    expected = set()
    for model in ARCHITECTURES:
        last_size = int(ok[ok["model"] == model]["train_size"].max())
        early = f" ({style.format_int(last_size)})" if last_size != LARGEST else ""
        probe = "*" if model == "tabpfn_icl" else ""
        expected.add(f"{balanced_accuracy(table, model, last_size):.4f}{probe}{early}")
    assert {text.get_text() for text in ends} == expected
    assert len(ends) == len(ARCHITECTURES)
    assert {text.xyann[0] for text in ends} == {LARGEST * 2.2}


def test_training_size_figure_legend_lists_architectures_baselines_and_notes() -> None:
    fig = rf.draw_training_size_metrics(training_size_table())

    legend = fig.legends[0]
    size = style.format_int(LARGEST)
    assert [text.get_text() for text in legend.get_texts()] == [
        *[style.ARCHITECTURE_NAMES[model] for model in ARCHITECTURES],
        "Majority class",
        "Majority class per weld point",
        f"LITEMV at {size}: OOM error",
        f"FCNN at {size}: Time limit",
        f"* TabPFN at {size}: additional run without time limit",
    ]
    handles = legend.legend_handles
    majority, point = handles[len(ARCHITECTURES)], handles[len(ARCHITECTURES) + 1]
    assert (majority.get_linestyle(), majority.get_marker()) == (":", "None")
    assert (point.get_linestyle(), point.get_marker(), point.get_markersize()) == ("--", "o", 3)


def train_test_table() -> pd.DataFrame:
    rows = []
    for model_index, model in enumerate(ARCHITECTURES):
        for size_index, size in enumerate(SIZES):
            for metric_index, metric in enumerate(METRICS):
                failed = model == "fcnn" and size == LARGEST
                value = metric_value(model_index, size_index, metric_index)
                rows.append(
                    {
                        "model": model,
                        "train_size": size,
                        "metric": metric,
                        "status": "oom" if failed else "ok",
                        "probe": model == "tabpfn_icl" and size == SIZES[1],
                        "train": np.nan if failed else min(value + 0.25, 1.0),
                        "test_raw": np.nan if failed else value,
                        "test_effective": np.nan if failed else value / 2,
                    }
                )
    return pd.DataFrame(rows)


def test_train_test_figure_has_a_row_per_metric_and_a_column_per_architecture() -> None:
    fig = rf.draw_generalization_train_test(train_test_table())

    assert len(fig.axes) == len(METRICS) * len(ARCHITECTURES)
    grid = np.array(fig.axes).reshape(len(METRICS), len(ARCHITECTURES))
    assert [ax.get_title() for ax in grid[0]] == [style.ARCHITECTURE_NAMES[model] for model in ARCHITECTURES]
    assert [ax.get_ylabel() for ax in grid[:, 0]] == ["Balanced\nAccuracy", "F1-Macro", "MCC"]
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["Train", "Test uncorrected", "Test corrected"]
    for ax in grid[-1]:
        assert [label.get_text() for label in ax.get_xticklabels()] == SIZE_POWERS
    for ax in fig.axes:
        assert ax.get_xscale() == "log"
        assert list(ax.get_xticks()) == list(SIZES)
        assert len(ax.xaxis.get_minorticklocs()) == 0
        assert ax.get_xlim() == (SIZES[0] / 2, LARGEST * 2)
        assert ax.get_ylim() == (-0.025, 1.025)
        assert list(ax.get_yticks()) == [0.0, 0.5, 1.0]


def test_train_test_panel_draws_train_raw_and_corrected_lines_in_their_styles() -> None:
    table = train_test_table()

    fig = rf.draw_generalization_train_test(table)

    ax = fig.axes[0]
    train, raw, corrected = ax.lines
    sub = table[(table["model"] == "minirocket") & (table["metric"] == "balanced_accuracy")].set_index("train_size")
    assert list(train.get_ydata()) == list(sub["train"].reindex(SIZES))
    assert list(raw.get_ydata()) == list(sub["test_raw"].reindex(SIZES))
    assert list(corrected.get_ydata()) == list(sub["test_effective"].reindex(SIZES))
    assert [(line.get_linestyle(), line.get_marker(), line.get_linewidth()) for line in ax.lines] == [
        (":", "x", 1.0),
        ("-", "o", 1.0),
        ("--", "s", 1.0),
    ]
    assert to_rgba(train.get_color()) == to_rgba("#666666")
    assert (
        to_rgba(raw.get_color()) == to_rgba(corrected.get_color()) == to_rgba(style.ARCHITECTURE_COLORS["minirocket"])
    )
    assert [line.get_markersize() for line in ax.lines] == [3, 4, 2.5]
    assert to_rgba(raw.get_markerfacecolor()) == to_rgba("white")
    assert [line.get_markeredgewidth() for line in (raw, corrected)] == [0.7, 0.4]


def test_train_test_panel_names_failed_cells_and_stars_probe_cells() -> None:
    fig = rf.draw_generalization_train_test(train_test_table())

    fcnn_panel = fig.axes[ARCHITECTURES.index("fcnn")]
    tabpfn_panel = fig.axes[ARCHITECTURES.index("tabpfn_icl")]
    assert [(text.get_text(), text.get_position()[0]) for text in fcnn_panel.texts] == [("OOM error", LARGEST)]
    assert [(text.get_text(), text.xy[0]) for text in tabpfn_panel.texts] == [("*", SIZES[1])]
    assert len(fig.axes[0].texts) == 0


def prior_table() -> pd.DataFrame:
    rows = []
    for line_index, line in enumerate(PRIOR_LINE_ORDER):
        for size_index, size in enumerate(SIZES):
            row: dict[str, Any] = {"line": line, "train_size": size}
            for metric_index, metric in enumerate(METRICS):
                row[metric] = 0.25 + 0.05 * (line_index + size_index + metric_index)
            rows.append(row)
    return pd.DataFrame(rows)


def test_prior_matrix_figure_draws_every_line_on_a_log_size_axis() -> None:
    table = prior_table()

    fig = rf.draw_prior_correction_matrix(table)

    assert len(fig.axes) == len(METRICS)
    for ax, metric in zip(fig.axes, METRICS, strict=True):
        assert ax.get_xscale() == "log"
        assert list(ax.get_xticks()) == list(SIZES)
        assert [label.get_text() for label in ax.get_xticklabels()] == [style.format_int(size) for size in SIZES]
        assert len(ax.xaxis.get_minorticklocs()) == 0
        assert ax.get_xlim() == (SIZES[0] / 2, LARGEST * 2)
        assert ax.get_xlabel() == AXIS_TRAINING_SIZE
        assert len(ax.lines) == len(PRIOR_LINE_ORDER)
        values = table[metric].to_numpy(dtype=float)
        pad = (values.max() - values.min()) * 0.12
        assert ax.get_ylim() == (pytest.approx(values.min() - pad), pytest.approx(min(values.max() + pad, 1.0)))
        for line_key, line in zip(PRIOR_LINE_ORDER, ax.lines, strict=True):
            label, color, marker, linestyle = PRIOR_STYLES[line_key]
            assert (line.get_label(), line.get_marker(), line.get_linestyle()) == (label, marker, linestyle)
            assert to_rgba(line.get_color()) == to_rgba(color)
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        PRIOR_STYLES[key][0] for key in PRIOR_LINE_ORDER
    ]


def subsets_table() -> pd.DataFrame:
    rows = []
    for size_index, size in enumerate(SIZES):
        for subset_index, subset in enumerate(SUBSET_STYLES):
            rows.append(
                {
                    "train_size": size,
                    "subset": subset,
                    "balanced_accuracy": 0.25 + 0.05 * (size_index + subset_index),
                }
            )
    return pd.DataFrame(rows)


def test_feature_subset_figure_groups_one_bar_per_subset_and_size() -> None:
    table = subsets_table()

    fig = rf.draw_tabpfn_feature_subsets(table)

    ax = fig.axes[0]
    assert len(ax.patches) == len(SIZES) * len(SUBSET_STYLES)
    for subset_index, subset in enumerate(SUBSET_STYLES):
        label, color = SUBSET_STYLES[subset]
        bars = ax.containers[subset_index]
        assert bars.get_label() == label
        expected = [float(v) for v in table[table["subset"] == subset].sort_values("train_size")["balanced_accuracy"]]
        assert [patch.get_height() for patch in bars.patches] == expected
        assert {to_rgba(patch.get_facecolor()) for patch in bars.patches} == {to_rgba(color)}
    assert [label.get_text() for label in ax.get_xticklabels()] == SIZE_POWERS
    assert ax.get_ylim() == (0.0, 1.0)
    assert ax.get_xlabel() == "Training welds"
    assert ax.get_ylabel() == style.METRIC_LABELS["balanced_accuracy"]
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "Chance level (0.25)",
        "Metadata only",
        "Catch22 only",
        "Metadata and Catch22",
    ]


def test_feature_subset_figure_writes_each_value_above_its_bar_in_the_series_color() -> None:
    table = subsets_table()

    fig = rf.draw_tabpfn_feature_subsets(table)

    ax = fig.axes[0]
    assert len(ax.texts) == len(SIZES) * len(SUBSET_STYLES)
    for subset_index, subset in enumerate(SUBSET_STYLES):
        color = SUBSET_STYLES[subset][1]
        bars = ax.containers[subset_index]
        texts = ax.texts[subset_index * len(SIZES) : (subset_index + 1) * len(SIZES)]
        for patch, text in zip(bars.patches, texts, strict=True):
            assert text.get_text() == f"{patch.get_height():.3f}"
            assert text.xy == (patch.get_x() + patch.get_width() / 2, patch.get_height())
            assert text.xyann == (0, style.VALUE_LABEL_OFFSET_PT)
            assert to_rgba(text.get_color()) == to_rgba(color)
            assert (text.get_ha(), text.get_va(), text.get_fontsize()) == ("center", "bottom", style.LABEL_PT)
    chance = [line for line in ax.lines if list(line.get_ydata()) == [0.25] * 2]
    assert len(chance) == 1
    assert chance[0].get_label() == "Chance level (0.25)"


def test_label_bars_writes_formatted_values_above_the_bars() -> None:
    _, ax = plt.subplots()
    positions = [0.0, 1.0, 2.0]
    values = [0.5, 0.25, 0.75]
    ax.bar(positions, values)

    style.label_bars(ax, positions, values)
    style.label_bars(ax, positions[:1], values[:1], decimals=2)

    assert [text.get_text() for text in ax.texts] == [f"{value:.4f}" for value in values] + ["0.50"]
    for text, position, value in zip(ax.texts, positions + positions[:1], values + values[:1], strict=True):
        assert text.xy == (position, value)
        assert text.xyann == (0, style.VALUE_LABEL_OFFSET_PT)
        assert text.get_ha() == "center"
        assert text.get_va() == "bottom"
        assert text.get_fontsize() == style.LABEL_PT
        assert to_rgba(text.get_color()) == to_rgba(plt.rcParams["text.color"])
