from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.cell_layout import PROBAS_FILE, SUMMARY_CSV_FILE, cell_out_dir
from axes.axis2_architecture_scaling.export_figure_data import critical_error_table, read_cells
from axes.axis2_architecture_scaling.plots.result_figures import STATUS_OK, STATUS_TIMEOUT
from axes.axis2_architecture_scaling.run_factory_metrics import factory_metrics_table, main
from lib.splits.split_bundle import SPLIT_TEST_META_FILE

SIZE = 1_000_000
CLASSES = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
FACTORIES = ["A", "A", "A", "A", "B", "B", "B", "B"]
# no Burnt Spot at A, no Surface Defect at B
Y_TEST = np.array([1, 1, 2, 3, 1, 2, 2, 0])
ALL_OK = np.full(len(Y_TEST), 2)


def confusion(y_pred: np.ndarray) -> list[list[int]]:
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (Y_TEST, y_pred), 1)
    return matrix.tolist()


def write_cell(run_dir: Path, model: str, y_pred_raw: np.ndarray, y_pred_posthoc: np.ndarray) -> None:
    cell_dir = cell_out_dir(run_dir, model, SIZE)
    cell_dir.mkdir(parents=True)
    np.savez(cell_dir / PROBAS_FILE, y_test=Y_TEST, y_pred_test=y_pred_raw, y_pred_test_posthoc=y_pred_posthoc)
    metrics = {
        "class_names": CLASSES,
        "confusion_matrix": confusion(y_pred_raw),
        "posthoc_confusion_matrix": confusion(y_pred_posthoc),
    }
    (cell_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def write_summary(run_dir: Path, statuses: dict[str, str]) -> None:
    rows = [{"model": model, "train_size": SIZE, "status": status} for model, status in statuses.items()]
    pd.DataFrame(rows).to_csv(run_dir / SUMMARY_CSV_FILE, index=False)


@pytest.fixture
def runs(tmp_path: Path) -> tuple[Path, Path, Path]:
    run_dir, probe_run_dir, split_dir = tmp_path / "run", tmp_path / "probe", tmp_path / "split"
    for directory in (run_dir, probe_run_dir, split_dir):
        directory.mkdir()
    pd.DataFrame({"factory": FACTORIES}).to_parquet(split_dir / SPLIT_TEST_META_FILE)

    write_cell(run_dir, "quant", ALL_OK, np.array([1, 2, 2, 3, 1, 2, 0, 2]))
    write_cell(run_dir, "hybrid", np.array([1, 1, 2, 3, 0, 2, 2, 0]), ALL_OK)
    write_cell(run_dir, "tabpfn_icl", Y_TEST, ALL_OK)
    write_cell(run_dir, "fcnn", ALL_OK, Y_TEST)
    write_cell(probe_run_dir, "litemv", ALL_OK, Y_TEST)
    finished = dict.fromkeys(("quant", "hybrid", "tabpfn_icl", "fcnn"), STATUS_OK)
    write_summary(run_dir, {**finished, "litemv": STATUS_TIMEOUT})
    write_summary(probe_run_dir, {"litemv": STATUS_OK})
    return run_dir, probe_run_dir, split_dir


def rows_of(table: pd.DataFrame, model: str) -> pd.DataFrame:
    return table[table["model"] == model].set_index("factory")


def test_posthoc_model_is_scored_per_factory_on_corrected_predictions(runs: tuple[Path, Path, Path]) -> None:
    table = factory_metrics_table(*runs)

    quant = rows_of(table, "quant")
    assert list(quant.index) == ["A", "B", "total"]
    assert list(quant["n_test"]) == [4, 4, 8]
    assert list(quant["support_Critical_Error"]) == [2, 1, 3]
    assert list(quant["recall_Critical_Error"]) == pytest.approx([0.5, 1.0, 2 / 3])
    # mean recall over the classes present at the factory
    assert list(quant["balanced_accuracy"]) == pytest.approx([2.5 / 3, 1.5 / 3, (2 / 3 + 2 / 3 + 1 + 0) / 4])


def test_posthoc_excluded_model_is_scored_on_raw_predictions(runs: tuple[Path, Path, Path]) -> None:
    hybrid = rows_of(factory_metrics_table(*runs), "hybrid")

    assert list(hybrid["recall_Critical_Error"]) == pytest.approx([1.0, 0.0, 2 / 3])
    assert list(hybrid["balanced_accuracy"]) == pytest.approx([1.0, 2 / 3, (2 / 3 + 1 + 1 + 1) / 4])


def test_finished_probe_cell_replaces_main_run_cell(runs: tuple[Path, Path, Path]) -> None:
    table = factory_metrics_table(*runs)

    litemv = rows_of(table, "litemv")
    assert litemv["probe"].all()
    assert list(litemv["recall_Critical_Error"]) == pytest.approx([1.0, 1.0, 1.0])
    assert not rows_of(table, "quant")["probe"].any()
    assert list(table["model"].unique()) == ["tabpfn_icl", "hybrid", "litemv", "quant", "fcnn"]


def test_written_table_fills_factory_recall_of_exporter(runs: tuple[Path, Path, Path], tmp_path: Path) -> None:
    run_dir, probe_run_dir, split_dir = runs
    out_dir = tmp_path / "out"
    argv = ["--run-dir", str(run_dir), "--probe-run-dir", str(probe_run_dir), "--split-dir", str(split_dir)]
    main([*argv, "--out-dir", str(out_dir)])

    factories = pd.read_csv(next(out_dir.glob("*.csv")))
    exported = critical_error_table(read_cells(run_dir, probe_run_dir), factories, "A", "B").set_index("model")

    assert exported.loc["quant", "recall_factory_a"] == 0.5
    assert exported.loc["quant", "recall_factory_b"] == 1.0
    assert exported.loc["hybrid", "recall_factory_b"] == 0.0
    assert exported.loc["litemv", "recall_factory_a"] == 1.0


def test_test_metadata_of_another_split_is_rejected(runs: tuple[Path, Path, Path]) -> None:
    run_dir, probe_run_dir, split_dir = runs
    pd.DataFrame({"factory": FACTORIES[:-1]}).to_parquet(split_dir / SPLIT_TEST_META_FILE)

    with pytest.raises(ValueError, match="test metadata"):
        factory_metrics_table(run_dir, probe_run_dir, split_dir)
