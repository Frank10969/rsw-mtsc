from __future__ import annotations

import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from lib.constants import DEFAULT_DPI
from lib.visualization.common import VECTOR_SUFFIX, finish_plot, save_figure

AXIS_LABEL = "Train size"


@pytest.fixture
def labelled_figure():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [0.4, 0.6, 0.7])
    ax.set_xlabel(AXIS_LABEL)
    yield fig
    plt.close(fig)


def test_both_files_are_written_under_one_name(tmp_path, labelled_figure):
    target = tmp_path / "scaling_balanced_accuracy.png"

    save_figure(labelled_figure, target)

    assert target.exists()
    assert target.with_suffix(VECTOR_SUFFIX).exists()


def test_axis_labels_survive_as_text_not_as_paths(tmp_path, labelled_figure):
    save_figure(labelled_figure, tmp_path / "figure.png")

    svg = (tmp_path / "figure.svg").read_text(encoding="utf-8")
    texts = [element.text for element in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")]

    assert AXIS_LABEL in svg
    assert any((text or "").strip() == AXIS_LABEL for text in texts)


def test_save_figure_scopes_svg_fonttype_without_mutating_rcparams(tmp_path, labelled_figure):
    before = plt.rcParams["svg.fonttype"]

    save_figure(labelled_figure, tmp_path / "scoped.png")

    assert plt.rcParams["svg.fonttype"] == before
    assert AXIS_LABEL in (tmp_path / "scoped.svg").read_text(encoding="utf-8")


def test_finish_plot_also_writes_both(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2])
    ax.set_xlabel(AXIS_LABEL)
    target = tmp_path / "finish.png"

    finish_plot(fig, str(target))

    assert target.exists() and target.with_suffix(VECTOR_SUFFIX).exists()
    assert AXIS_LABEL in target.with_suffix(VECTOR_SUFFIX).read_text(encoding="utf-8")


def test_raster_export_is_unchanged(tmp_path, labelled_figure):
    target = tmp_path / "figure.png"
    save_figure(labelled_figure, target)
    from_helper = target.read_bytes()

    target.unlink()
    labelled_figure.savefig(target, dpi=DEFAULT_DPI, bbox_inches="tight")

    assert from_helper == target.read_bytes()


def test_a_note_in_a_real_figure_is_removable_as_one_object(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [0.4, 0.6, 0.6])
    ax.annotate("annotation", xy=(3, 0.6), xytext=(-12, 18), textcoords="offset points", fontsize=7)
    save_figure(fig, tmp_path / "note.png")
    plt.close(fig)

    svg = (tmp_path / "note.svg").read_text(encoding="utf-8")

    assert "annotation" in svg
    assert "<defs" not in svg or "arrow" not in svg.lower()
