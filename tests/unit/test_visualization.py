import ast
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from lib.visualization import finish_plot, plot_confusion_matrix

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
        "import importlib, pathlib; "
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
        "before = plt.rcParams.copy(); "
        "src_root = pathlib.Path('src'); "
        "targets = ['lib.visualization', *[f'lib.visualization.{p.stem}' for p in sorted((src_root / 'lib' / 'visualization').glob('*.py')) if p.stem != '__init__']]; "
        "targets += [f'axes.{p.parents[1].name}.plots.{p.stem}' if p.stem != '__init__' else f'axes.{p.parents[1].name}.plots' for p in sorted(src_root.glob('axes/*/plots/*.py'))]; "
        "[importlib.import_module(name) for name in targets]; "
        "assert plt.rcParams == before"
    )
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-c", probe], cwd=repo_root, check=True)


def test_plot_confusion_matrix_has_no_visible_gridlines(synthetic_predictions) -> None:
    y_test, y_pred = synthetic_predictions
    plot_confusion_matrix(y_test, y_pred, CLASS_NAMES)
    fig = plt.gcf()
    gridlines = [line for ax in fig.axes for line in [*ax.get_xgridlines(), *ax.get_ygridlines()]]
    assert not any(line.get_visible() for line in gridlines)
    plt.close("all")


def test_src_modules_do_not_call_style_use() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src"
    offenders: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "use"
                and (
                    (isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "style")
                    or (isinstance(node.func.value, ast.Name) and node.func.value.id == "style")
                )
            ):
                offenders.append(f"{path.relative_to(src_root)}:{node.lineno}")
    assert offenders == []
