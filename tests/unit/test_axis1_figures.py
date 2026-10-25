import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from axes.axis1_preprocessing import export_figure_data
from axes.axis1_preprocessing.core.pipelines import NORM_LEVELS, PIPELINE_LEVELS, TRIM_LEVELS
from axes.axis1_preprocessing.plots import result_figures as rf
from axes.axis1_preprocessing.run_figures import render_figures
from lib.visualization.layout import read_table
from tests.unit.axis1_fakes import CLASS_NAMES

FAR_BASELINE = 0.1
NEAR_BASELINE = 0.5
TRIM_HANDLES = 3


def cell_table(rng: np.random.Generator, baseline: float | None) -> pd.DataFrame:
    rows = []
    for metric, trim, norm in itertools.product(rf.METRICS, TRIM_LEVELS, NORM_LEVELS):
        mean = rng.uniform(0.45, 0.55)
        rows.append(
            {"metric": metric, "trim": trim, "norm": norm, "mean": mean, "min": mean - 0.01, "max": mean + 0.01}
        )
    table = pd.DataFrame(rows)
    if baseline is not None:
        table["baseline"] = baseline
    return table


def confusion_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for trim, norm in itertools.product(TRIM_LEVELS, NORM_LEVELS):
        counts = rng.integers(1, 100, size=(len(CLASS_NAMES), len(CLASS_NAMES)))
        shares = counts / counts.sum(axis=1, keepdims=True)
        for (i, j), count in np.ndenumerate(counts):
            rows.append(
                {
                    "trim": trim,
                    "norm": norm,
                    "true_class": CLASS_NAMES[i],
                    "predicted_class": CLASS_NAMES[j],
                    "count": count,
                    "share": shares[i, j],
                    "share_min": shares[i, j] * 0.9,
                    "share_max": min(shares[i, j] * 1.1, 1.0),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    tables = {
        rf.STEM_PRIMARY: cell_table(rng, FAR_BASELINE),
        rf.STEM_GAP: cell_table(rng, None),
        rf.STEM_CONFUSION: confusion_table(rng),
    }
    for stem, table in tables.items():
        table.to_csv(tmp_path / f"{stem}.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("stem", list(rf.FIGURES))
def test_figure_renders_from_csv(data_dir: Path, stem: str) -> None:
    fig = rf.FIGURES[stem](read_table(data_dir, stem))
    assert fig.axes


def test_render_figures_writes_one_png_per_figure(data_dir: Path, tmp_path: Path) -> None:
    paths = render_figures(data_dir, tmp_path / "figures")
    assert sorted(path.stem for path in paths) == sorted(rf.FIGURES)
    assert all(path.stat().st_size > 0 for path in paths)


def test_far_baseline_is_edge_mark_and_near_baseline_a_line() -> None:
    rng = np.random.default_rng(1)
    far = rf.draw_primary_metrics(cell_table(rng, FAR_BASELINE))
    near = rf.draw_primary_metrics(cell_table(rng, NEAR_BASELINE))
    assert len(far.legends[0].legend_handles) == TRIM_HANDLES
    assert len(near.legends[0].legend_handles) == TRIM_HANDLES + 1
    assert any(rf.ARROW_DOWN in text.get_text() for text in far.axes[0].texts)


def test_confusion_panels_show_seed_range_on_diagonal(data_dir: Path) -> None:
    figure = rf.draw_confusion_matrices(read_table(data_dir, rf.STEM_CONFUSION))
    first = figure.axes[0]
    diagonal = [text.get_text() for text in first.texts if "\n" in text.get_text() and "%" in text.get_text()]
    assert len(diagonal) == len(CLASS_NAMES)
    assert rf.seed_span_text(0.3, 0.3) == f"30{rf.EN_DASH}30"


def test_export_writes_the_three_figure_tables(tmp_path: Path) -> None:
    n_classes = len(CLASS_NAMES)
    seeds = [
        {
            **{f"rerun_test_{metric}": 0.5 + 0.1 * seed for metric in rf.METRICS},
            **{f"rerun_generalization_gap_{metric}": 0.1 * seed for metric in rf.METRICS},
            "rerun_test_confusion_matrix": (np.eye(n_classes, dtype=int) * (seed + 1) + 1).tolist(),
        }
        for seed in range(2)
    ]
    summary = {
        "class_names": CLASS_NAMES,
        "n_test": 10,
        "results": [{"pipeline": pipeline, "per_seed": seeds} for pipeline in PIPELINE_LEVELS],
    }
    reference = {"n_test": 10, "metrics": dict.fromkeys(rf.METRICS, 0.3)}
    (tmp_path / export_figure_data.SUMMARY_FILE).write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / export_figure_data.POINT_REFERENCE_FILE).write_text(json.dumps(reference), encoding="utf-8")

    paths = export_figure_data.export_figure_data(tmp_path, tmp_path / "data")
    assert sorted(path.stem for path in paths) == sorted(rf.FIGURES)
    primary = read_table(tmp_path / "data", rf.STEM_PRIMARY)
    assert primary[[rf.MEAN_COLUMN, rf.MIN_COLUMN, rf.MAX_COLUMN]].iloc[0].tolist() == pytest.approx([0.55, 0.5, 0.6])
    assert (primary[rf.BASELINE_COLUMN] == 0.3).all()
    confusion = read_table(tmp_path / "data", rf.STEM_CONFUSION)
    row_sums = confusion.groupby([rf.TRIM_COLUMN, rf.NORM_COLUMN, rf.TRUE_COLUMN])[rf.SHARE_COLUMN].sum()
    assert row_sums.tolist() == pytest.approx([1.0] * len(row_sums))
