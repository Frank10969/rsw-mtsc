from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from axes.axis2_architecture_scaling import export_figure_data as export
from axes.axis2_architecture_scaling.core.factory_metrics import CRITICAL_ERROR_ORDER
from axes.axis2_architecture_scaling.plots import result_figures as rf
from tests.unit.axis2_fakes import CLASS_NAMES_KEY, cell_row, write_cell_metrics

CONFUSION_MATRIX = [
    [50, 0, 0, 1],
    [0, 20, 0, 0],
    [0, 0, 10, 0],
    [0, 0, 1, 3],
]


def finished_cell(run_dir: Path, model: str) -> dict:
    metrics = {
        CLASS_NAMES_KEY: list(rf.CLASSES),
        export.RAW_MATRIX_KEY: CONFUSION_MATRIX,
        export.POSTHOC_MATRIX_KEY: CONFUSION_MATRIX,
    }
    write_cell_metrics(run_dir, model, rf.LARGEST, metrics)
    return cell_row(run_dir, model, rf.LARGEST, rf.STATUS_OK)


def test_critical_error_table_leaves_counts_of_unfinished_cell_empty(tmp_path: Path) -> None:
    rows = [
        cell_row(tmp_path, model, rf.LARGEST, rf.STATUS_TIMEOUT)
        if model == "litemv"
        else finished_cell(tmp_path, model)
        for model in CRITICAL_ERROR_ORDER
    ]

    table = export.critical_error_table(pd.DataFrame(rows), None, "", "").set_index(rf.MODEL_COLUMN)

    assert table.loc["litemv", ["tp", "fp", "precision"]].isna().all()
    assert table.loc["quant", "tp"] == 3
    assert table.loc["quant", "fp"] == 1
    assert table.loc["quant", "precision"] == 0.75
    assert table["tp"].astype(str).tolist() == ["3", "3", "<NA>", "3", "3"]


def test_factory_table_without_factory_values_stops_the_exporter(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit):
        export.main(["--run-dir", str(tmp_path), "--factory-table", str(tmp_path / "factories.csv")])

    assert "--factory-a" in capsys.readouterr().err
