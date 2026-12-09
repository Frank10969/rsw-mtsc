from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from axes.axis1_preprocessing.plots.figures import (
    plot_case_upset,
    plot_cross_pipeline,
    plot_overview,
    plot_pipeline,
    plot_point_upset,
)
from lib.visualization.common import finish_plot
from lib.visualization.confusion import plot_confusion_matrix

CLASS_NAMES = ["OK", "Burnt Spot", "Critical Error"]
Y_TEST = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2])
Y_PRED = np.array([0, 0, 1, 0, 1, 1, 0, 2, 1])


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    yield
    plt.close("all")


@pytest.fixture
def saved_figures(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Figure, str]]:
    saved: list[tuple[Figure, str]] = []
    original = Figure.savefig

    def recording_savefig(self: Figure, fname: Any, *args: Any, **kwargs: Any) -> Any:
        saved.append((self, Path(fname).name))
        return original(self, fname, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", recording_savefig)
    return saved


def heatmap_axes(fig: Figure) -> list[Any]:
    return [ax for ax in fig.axes if ax.get_title()]


def cell_texts(ax: Any) -> list[str]:
    return [text.get_text() for text in ax.texts]


def test_confusion_figure_shows_counts_and_row_shares_side_by_side(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plt, "show", lambda: None)

    plot_confusion_matrix(Y_TEST, Y_PRED, CLASS_NAMES, title_suffix="demo")

    fig = plt.gcf()
    counts, shares = heatmap_axes(fig)
    assert tuple(fig.get_size_inches()) == (14, 6)
    assert counts.get_title() == "Confusion Matrix demo"
    assert shares.get_title() == "Normalized Confusion Matrix demo"
    assert counts.title.get_fontweight() == "bold"
    for ax in (counts, shares):
        assert ax.get_xlabel() == "Predicted Label"
        assert ax.get_ylabel() == "True Label"
        assert [label.get_text() for label in ax.get_xticklabels()] == CLASS_NAMES
        assert [label.get_text() for label in ax.get_yticklabels()] == CLASS_NAMES
    expected_counts = np.array([[3, 1, 0], [1, 2, 0], [0, 1, 1]])
    np.testing.assert_array_equal(counts.collections[0].get_array().reshape(3, 3), expected_counts)
    np.testing.assert_array_equal(
        shares.collections[0].get_array().reshape(3, 3), expected_counts / expected_counts.sum(axis=1, keepdims=True)
    )
    assert cell_texts(counts) == [str(value) for value in expected_counts.ravel()]
    assert cell_texts(shares) == [
        f"{value:.2%}" for value in (expected_counts / expected_counts.sum(axis=1, keepdims=True)).ravel()
    ]
    assert counts.collections[0].get_cmap().name == "Blues"
    assert shares.collections[0].get_cmap().name == "Greens"


def test_confusion_figure_without_suffix_has_plain_titles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plt, "show", lambda: None)

    plot_confusion_matrix(Y_TEST, Y_PRED, CLASS_NAMES)

    counts, shares = heatmap_axes(plt.gcf())
    assert counts.get_title() == "Confusion Matrix"
    assert shares.get_title() == "Normalized Confusion Matrix"


def test_confusion_figure_gives_a_class_without_test_cases_zero_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plt, "show", lambda: None)

    plot_confusion_matrix(np.array([0, 0, 1]), np.array([0, 2, 1]), CLASS_NAMES)

    shares = heatmap_axes(plt.gcf())[1]
    expected = np.array([[0.5, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(shares.collections[0].get_array().reshape(3, 3), expected)
    assert cell_texts(shares)[6:] == ["0.00%", "0.00%", "0.00%"]


def test_confusion_figure_is_saved_closed_and_not_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved_figures: list[tuple[Figure, str]]
) -> None:
    shown: list[bool] = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))

    plot_confusion_matrix(Y_TEST, Y_PRED, CLASS_NAMES, save_path=str(tmp_path / "cm" / "confusion.png"))

    assert shown == []
    assert (tmp_path / "cm" / "confusion.png").is_file()
    assert (tmp_path / "cm" / "confusion.svg").is_file()
    assert [name for _, name in saved_figures] == ["confusion.png", "confusion.svg"]
    assert plt.get_fignums() == []


def test_pipeline_figure_is_titled_with_the_pipeline_folder(
    tmp_path: Path, saved_figures: list[tuple[Figure, str]]
) -> None:
    pipeline_dir = tmp_path / "pad_global_z"

    plot_pipeline(Y_TEST, Y_PRED, CLASS_NAMES, pipeline_dir)

    assert (pipeline_dir / "confusion_matrix.png").is_file()
    assert (pipeline_dir / "confusion_matrix.svg").is_file()
    counts, shares = heatmap_axes(saved_figures[0][0])
    assert counts.get_title() == "Confusion Matrix pad_global_z"
    assert shares.get_title() == "Normalized Confusion Matrix pad_global_z"


def labelled_figure() -> Figure:
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, 1])
    ax.set_ylabel("a very long vertical axis label for the layout")
    return fig


def test_finish_plot_tightens_the_layout_of_the_current_figure(tmp_path: Path) -> None:
    reference = labelled_figure()
    reference.tight_layout()
    target = labelled_figure()

    finish_plot(target, str(tmp_path / "out.png"))

    assert target.axes[0].get_position().bounds == reference.axes[0].get_position().bounds
    assert target.axes[0].get_position().bounds != labelled_figure().axes[0].get_position().bounds


def test_finish_plot_saves_png_and_svg_then_closes(tmp_path: Path) -> None:
    fig = labelled_figure()

    finish_plot(fig, str(tmp_path / "sub" / "out.png"))

    assert (tmp_path / "sub" / "out.png").is_file()
    assert (tmp_path / "sub" / "out.svg").is_file()
    assert not plt.fignum_exists(fig.number)


def test_finish_plot_accepts_a_path_object(tmp_path: Path) -> None:
    finish_plot(labelled_figure(), tmp_path / "path_object.png")

    assert (tmp_path / "path_object.png").is_file()


def test_finish_plot_shows_the_figure_without_a_path(monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[bool] = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))
    fig = labelled_figure()

    finish_plot(fig)

    assert shown == [True]
    assert plt.fignum_exists(fig.number)


def test_overview_figure_has_one_bar_panel_per_metric(tmp_path: Path, saved_figures: list[tuple[Figure, str]]) -> None:
    results = [
        {
            "pipeline": "raw",
            "test_f1_macro": 0.5,
            "test_mcc": 0.25,
            "generalization_gap_f1_macro": 0.125,
            "test_f1_macro_std": 0.05,
        },
        {"pipeline": "trim", "test_f1_macro": 0.75, "test_mcc": 0.5, "generalization_gap_f1_macro": 0.25},
    ]

    plot_overview(results, 640, tmp_path / "overview.png")

    fig = saved_figures[0][0]
    assert (tmp_path / "overview.png").is_file()
    assert [name for _, name in saved_figures] == ["overview.png", "overview.svg"]
    assert fig._suptitle.get_text() == "Preprocessing pipelines x MiniROCKET (train n=640)"
    assert [ax.get_title() for ax in fig.axes] == ["Test F1-Macro", "Test MCC", "Generalization Gap F1-Macro"]
    first = fig.axes[0]
    assert [patch.get_height() for patch in first.patches] == [0.5, 0.75]
    assert [label.get_text() for label in first.get_xticklabels()] == ["raw", "trim"]
    assert [label.get_rotation() for label in first.get_xticklabels()] == [30.0, 30.0]
    assert [text.get_text() for text in first.texts] == ["0.500", "0.750"]
    assert [text.get_text() for text in fig.axes[1].texts] == ["0.250", "0.500"]
    assert first.containers[0].has_yerr
    assert first.patches[0].get_facecolor()[:3] == pytest.approx((70 / 255, 130 / 255, 180 / 255))


def error_predictions() -> dict[str, np.ndarray]:
    return {"raw": np.array([0, 0, 1, 0, 1, 1, 0, 2, 1]), "trim": np.array([0, 1, 1, 0, 1, 1, 0, 2, 2])}


def stacked_bar_titles(fig: Figure) -> list[str]:
    return [ax.get_ylabel() for ax in fig.axes if ax.get_ylabel()]


def test_case_upset_counts_misclassified_welds_and_stacks_bars_by_true_class(
    tmp_path: Path, saved_figures: list[tuple[Figure, str]]
) -> None:
    pytest.importorskip("upsetplot")

    plot_case_upset(error_predictions(), Y_TEST, CLASS_NAMES, tmp_path / "upset_cases.png")

    fig = saved_figures[0][0]
    assert (tmp_path / "upset_cases.png").is_file()
    assert fig._suptitle.get_text() == "Misclassified cases per pipeline combination (4 of 9)"
    assert stacked_bar_titles(fig) == ["Intersection size", "True class"]
    assert fig._suptitle.get_fontsize() == 11


def test_case_upset_writes_nothing_when_no_weld_is_misclassified(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("upsetplot")
    perfect = {"raw": Y_TEST.copy(), "trim": Y_TEST.copy()}

    with caplog.at_level(logging.INFO, logger="axes.axis1_preprocessing.plots.figures"):
        plot_case_upset(perfect, Y_TEST, CLASS_NAMES, tmp_path / "upset_cases.png")

    assert caplog.messages == ["No misclassified cases; skipping case UpSet."]
    assert list(tmp_path.iterdir()) == []


def test_point_upset_counts_points_with_an_error_and_names_the_bar_group(
    tmp_path: Path, saved_figures: list[tuple[Figure, str]]
) -> None:
    pytest.importorskip("upsetplot")
    points = np.array(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4", "p4"])

    plot_point_upset(error_predictions(), Y_TEST, points, CLASS_NAMES, tmp_path / "upset_points.png")

    fig = saved_figures[0][0]
    assert (tmp_path / "upset_points.png").is_file()
    assert fig._suptitle.get_text() == "Welding points with misclassifications per pipeline combination (3 points)"
    assert stacked_bar_titles(fig) == ["Intersection size", "True class (point mode)"]


def test_point_upset_writes_nothing_when_no_point_has_an_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("upsetplot")
    perfect = {"raw": Y_TEST.copy()}
    points = np.array(["p1"] * 9)

    with caplog.at_level(logging.INFO, logger="axes.axis1_preprocessing.plots.figures"):
        plot_point_upset(perfect, Y_TEST, points, CLASS_NAMES, tmp_path / "upset_points.png")

    assert caplog.messages == ["No misclassified points; skipping point UpSet."]
    assert list(tmp_path.iterdir()) == []


def test_cross_pipeline_figures_are_written_into_the_run_folder(tmp_path: Path) -> None:
    pytest.importorskip("upsetplot")
    points = np.array(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4", "p4"])
    results = [
        {"pipeline": "raw", "test_f1_macro": 0.5, "test_mcc": 0.25, "generalization_gap_f1_macro": 0.125},
        {"pipeline": "trim", "test_f1_macro": 0.75, "test_mcc": 0.5, "generalization_gap_f1_macro": 0.25},
    ]

    plot_cross_pipeline(error_predictions(), Y_TEST, points, results, 640, CLASS_NAMES, tmp_path)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "comparison_f1_mcc_generalization_gap.png",
        "comparison_f1_mcc_generalization_gap.svg",
        "upset_cases.png",
        "upset_points.png",
    ]
