import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from lib.visualization import common, finish_plot, plot_confusion_matrix

N_CASES = 60


N_CLASSES = 3


CLASS_NAMES = ["class_A", "class_B", "class_C"]


@pytest.fixture()
def rng():
    return np.random.default_rng(42)


@pytest.fixture()
def synthetic_predictions(rng):
    y_test = np.repeat(np.arange(N_CLASSES), N_CASES // N_CLASSES)
    y_pred = y_test.copy()
    flip = rng.choice(len(y_pred), size=8, replace=False)
    y_pred[flip] = (y_pred[flip] + 1) % N_CLASSES
    return y_test, y_pred


def test_finish_plot_saves_figure_when_save_path_given(tmp_path) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    save_path = str(tmp_path / "test_fig.png")
    finish_plot(fig, save_path=save_path)
    assert (tmp_path / "test_fig.png").exists()


def test_finish_plot_calls_show_when_no_save_path(monkeypatch) -> None:
    called = []
    monkeypatch.setattr(plt, "show", lambda: called.append(True))
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    finish_plot(fig, save_path=None)
    assert len(called) == 1
    plt.close(fig)


def test_plot_confusion_matrix_creates_two_subplots(synthetic_predictions) -> None:
    y_test, y_pred = synthetic_predictions
    plot_confusion_matrix(y_test, y_pred, CLASS_NAMES)
    fig = plt.gcf()
    assert len(fig.axes) >= 2
    plt.close("all")


def test_plot_confusion_matrix_saves_to_file(tmp_path, synthetic_predictions) -> None:
    y_test, y_pred = synthetic_predictions
    save_path = str(tmp_path / "cm.png")
    plot_confusion_matrix(y_test, y_pred, CLASS_NAMES, save_path=save_path)
    assert (tmp_path / "cm.png").exists()


def test_importing_common_does_not_mutate_global_style_or_palette() -> None:
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
        "g = plt.rcParams['axes.grid']; s = plt.rcParams['svg.fonttype']; "
        "c = list(plt.rcParams['axes.prop_cycle'].by_key()['color']); "
        "import lib.visualization.common; "
        "assert plt.rcParams['axes.grid'] == g; "
        "assert plt.rcParams['svg.fonttype'] == s; "
        "assert list(plt.rcParams['axes.prop_cycle'].by_key()['color']) == c"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)

    before_grid = plt.rcParams["axes.grid"]
    before_cycle = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    with common.whitegrid_style():
        assert plt.rcParams["axes.grid"] is True
        assert len(plt.rcParams["axes.prop_cycle"].by_key()["color"]) == 6
    assert plt.rcParams["axes.grid"] == before_grid
    assert list(plt.rcParams["axes.prop_cycle"].by_key()["color"]) == before_cycle
