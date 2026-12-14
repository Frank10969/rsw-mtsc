from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from axes.axis2_architecture_scaling import export_figure_data as export
from axes.axis2_architecture_scaling.core.cell_layout import cell_out_dir
from axes.axis2_architecture_scaling.plots import result_figures as rf
from lib.io import METRICS_FILE, write_json_atomic

CONFUSION_MATRIX = [
    [50, 0, 0, 1],
    [0, 20, 0, 0],
    [0, 0, 10, 0],
    [0, 0, 1, 3],
]


def finished_cell(run_dir: Path, model: str) -> dict:
    write_json_atomic(
        cell_out_dir(run_dir, model, rf.LARGEST) / METRICS_FILE,
        {
            "class_names": list(rf.CLASSES),
            export.RAW_MATRIX_KEY: CONFUSION_MATRIX,
            export.POSTHOC_MATRIX_KEY: CONFUSION_MATRIX,
        },
    )
    return cell_row(run_dir, model, rf.STATUS_OK)


def cell_row(run_dir: Path, model: str, status: str) -> dict:
    return {
        rf.MODEL_COLUMN: model,
        rf.SIZE_COLUMN: rf.LARGEST,
        rf.STATUS_COLUMN: status,
        rf.PROBE_COLUMN: False,
        export.RUN_MODEL_COLUMN: model,
        export.RUN_DIR_COLUMN: str(run_dir),
    }


def test_critical_error_table_leaves_counts_of_unfinished_cell_empty(tmp_path: Path) -> None:
    rows = [
        cell_row(tmp_path, model, rf.STATUS_TIMEOUT) if model == "litemv" else finished_cell(tmp_path, model)
        for model in export.CRITICAL_ERROR_ORDER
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
