from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.plots import result_figures as rf
from axes.axis2_architecture_scaling.run_figures import render_figures
from lib.visualization.layout import CSV_SUFFIX, read_table

MODELS = (*rf.ARCHITECTURES, *rf.REFERENCES)
FAILED = {("minirocket", rf.LARGEST): rf.STATUS_OOM, ("litemv", rf.SIZES[1]): rf.STATUS_TIMEOUT}
PROBE = ("litemv", rf.LARGEST)


def cells() -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for model in MODELS:
        for size in rf.SIZES:
            status = FAILED.get((model, size), rf.STATUS_OK)
            rows.append(
                {
                    rf.MODEL_COLUMN: model,
                    rf.SIZE_COLUMN: size,
                    rf.STATUS_COLUMN: status,
                    rf.PROBE_COLUMN: (model, size) == PROBE,
                    "value": rng.uniform(0.1, 0.9) if status == rf.STATUS_OK else np.nan,
                }
            )
    return rows


def training_size_table() -> pd.DataFrame:
    return pd.DataFrame([{**row, **dict.fromkeys(rf.METRICS, row["value"])} for row in cells()])


def class_recall_table() -> pd.DataFrame:
    rows = [
        {
            **row,
            rf.CORRECTED_COLUMN: row[rf.MODEL_COLUMN] in ("quant", "litemv"),
            rf.CLASS_COLUMN: name,
            rf.RECALL_EFFECTIVE_COLUMN: row["value"],
            rf.RECALL_RAW_COLUMN: row["value"] / 2,
            rf.SUPPORT_COLUMN: 10 + index,
        }
        for row in cells()
        for index, name in enumerate(rf.CLASSES)
    ]
    return pd.DataFrame(rows)


def train_test_table() -> pd.DataFrame:
    rows = [
        {
            **row,
            rf.METRIC_COLUMN: metric,
            rf.TRAIN_COLUMN: row["value"],
            rf.TEST_RAW_COLUMN: row["value"] / 2,
            rf.TEST_EFFECTIVE_COLUMN: row["value"] / 3,
        }
        for row in cells()
        if row[rf.MODEL_COLUMN] in rf.ARCHITECTURES
        for metric in rf.METRICS
    ]
    return pd.DataFrame(rows)


TABLES = {
    rf.STEM_TRAINING_SIZE: training_size_table,
    rf.STEM_CLASS_RECALL: class_recall_table,
    rf.STEM_TRAIN_TEST: train_test_table,
}


@pytest.mark.parametrize("stem", list(rf.FIGURES))
def test_figure_renders_from_csv(tmp_path: Path, stem: str) -> None:
    TABLES[stem]().to_csv(tmp_path / f"{stem}{CSV_SUFFIX}", index=False)
    fig = rf.FIGURES[stem](read_table(tmp_path, stem))
    assert fig.axes


def test_render_figures_writes_every_png(tmp_path: Path) -> None:
    for stem, table in TABLES.items():
        table().to_csv(tmp_path / f"{stem}{CSV_SUFFIX}", index=False)
    paths = render_figures(tmp_path, tmp_path / "figures")
    assert sorted(path.stem for path in paths) == sorted(rf.FIGURES)
    assert all(path.stat().st_size > 0 for path in paths)


def test_spread_labels_keeps_min_gap() -> None:
    placed = rf.spread_labels({"a": 0.5, "b": 0.49, "c": 0.2}, 0.06)
    assert placed == pytest.approx({"a": 0.5, "b": 0.44, "c": 0.2})


def test_probe_cell_is_not_connected() -> None:
    table = training_size_table()
    assert rf.ok_segments(table, "litemv") == []
    assert rf.ok_segments(table, "minirocket") == [list(rf.SIZES[:2])]
