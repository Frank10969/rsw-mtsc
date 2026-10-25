import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from axes.axis1_preprocessing.core.pipelines import NORM_LEVELS, TRIM_LEVELS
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
