"""Test metrics per factory of the axis 2 architectures at the largest size."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from axes.axis2_architecture_scaling.core.cell_layout import (
    PROBAS_FILE,
    cell_out_dir,
    default_run_dir,
    load_test_meta_rows,
)
from axes.axis2_architecture_scaling.core.model_groups import POSTHOC_EXCLUDED_MODELS
from axes.axis2_architecture_scaling.export_figure_data import (
    CRITICAL_ERROR_ORDER,
    FACTORY_RECALL_COLUMN,
    RUN_DIR_COLUMN,
    RUN_MODEL_COLUMN,
    is_ok,
    read_cells,
)
from axes.axis2_architecture_scaling.plots import result_figures as rf
from lib import paths
from lib.columns import FACTORY_COLUMN
from lib.evaluation.metrics import aggregate_metrics_from_confusion_matrix, metrics_from_confusion_matrix
from lib.io import METRICS_FILE, read_json
from lib.logging_setup import configure_root, get_logger
from lib.splits.split_bundle import frozen_split_dir
from lib.visualization.layout import write_table

logger = get_logger(__name__)

STEM_FACTORY_METRICS = "a2_factory_metrics_1m"
FACTORY_METRICS_SUBDIR = "factory_metrics"
TOTAL_FACTORY = "total"
N_TEST_COLUMN = "n_test"
SUPPORT_COLUMN = f"support_{rf.CRITICAL_ERROR.replace(' ', '_')}"
RAW_PREDICTION_KEY = "y_pred_test"
POSTHOC_PREDICTION_KEY = "y_pred_test_posthoc"


def default_factory_metrics_dir() -> Path:
    """Return the default output directory of the factory metrics."""
    return paths.results_dir() / "axes" / "axis2" / FACTORY_METRICS_SUBDIR


def effective_predictions(cell_dir: Path, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the test labels and the predictions behind the effective metrics of a cell.

    Post-hoc-excluded models keep their raw predictions, all other models use the post-hoc ones.
    """
    key = RAW_PREDICTION_KEY if model in POSTHOC_EXCLUDED_MODELS else POSTHOC_PREDICTION_KEY
    with np.load(cell_dir / PROBAS_FILE) as data:
        return np.asarray(data["y_test"]), np.asarray(data[key])


def factory_record(y_test: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, float]:
    """Return test welds, Critical Error cases, Balanced Accuracy and Critical Error recall."""
    matrix = confusion_matrix(y_test, y_pred, labels=np.arange(len(classes)))
    _, _, recall = metrics_from_confusion_matrix(matrix)
    index = classes.index(rf.CRITICAL_ERROR)
    return {
        N_TEST_COLUMN: int(matrix.sum()),
        SUPPORT_COLUMN: int(matrix[index].sum()),
        rf.BALANCED_ACCURACY_COLUMN: aggregate_metrics_from_confusion_matrix(matrix)["balanced_accuracy"],
        FACTORY_RECALL_COLUMN: float(recall[index]),
    }


def cell_rows(cell: pd.Series, factories: pd.Series) -> list[dict[str, Any]]:
    """Return one row per factory and one row over all test welds of a cell."""
    model = cell[rf.MODEL_COLUMN]
    cell_dir = cell_out_dir(cell[RUN_DIR_COLUMN], cell[RUN_MODEL_COLUMN], cell[rf.SIZE_COLUMN])
    y_test, y_pred = effective_predictions(cell_dir, model)
    # predictions and test metadata are joined by row order only
    if len(y_test) != len(factories):
        raise ValueError(f"{model}: {len(y_test)} test predictions but {len(factories)} test metadata rows")
    metrics = read_json(cell_dir / METRICS_FILE) or {}
    classes = list(metrics["class_names"])

    masks = [(factory, (factories == factory).to_numpy()) for factory in sorted(factories.unique())]
    masks.append((TOTAL_FACTORY, np.ones(len(factories), dtype=bool)))
    identity = {rf.MODEL_COLUMN: model, rf.PROBE_COLUMN: cell[rf.PROBE_COLUMN]}
    return [
        {**identity, FACTORY_COLUMN: factory, **factory_record(y_test[mask], y_pred[mask], classes)}
        for factory, mask in masks
    ]


def factory_metrics_table(
    run_dir: str | Path, probe_run_dir: str | Path | None, split_dir: str | Path
) -> pd.DataFrame:
    """Return the test metrics per factory of each architecture at the largest training size.

    Parameters
    ----------
    run_dir : str or Path
        Axis 2 run directory with ``summary.csv`` and the cell folders.
    probe_run_dir : str, Path or None
        Additional run whose finished cells replace those of the main run. None uses the main run only.
    split_dir : str or Path
        Frozen split whose test metadata hold the ``factory`` column in test order.

    Returns
    -------
    DataFrame
        One row per architecture in ``CRITICAL_ERROR_ORDER`` and factory, plus a ``total`` row, with
        ``n_test``, ``support_Critical_Error``, ``balanced_accuracy`` and ``recall_Critical_Error``.
        Architectures without a finished cell are left out.
    """
    factories = load_test_meta_rows(split_dir)[FACTORY_COLUMN]
    cells = read_cells(Path(run_dir), Path(probe_run_dir) if probe_run_dir is not None else None)
    rows: list[dict[str, Any]] = []
    for model in CRITICAL_ERROR_ORDER:
        matches = cells[(cells[rf.MODEL_COLUMN] == model) & (cells[rf.SIZE_COLUMN] == rf.LARGEST)]
        if matches.empty or not is_ok(matches.iloc[0]):
            logger.warning("No finished %s cell at the largest training size", model)
            continue
        rows.extend(cell_rows(matches.iloc[0], factories))
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    """Write the axis 2 test metrics per factory from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Score the axis 2 architectures per factory at the largest size.")
    parser.add_argument(
        "--run-dir", type=Path, default=None, help="axis 2 run directory (default <RESULTS_DIR>/axes/axis2/pooled)"
    )
    parser.add_argument("--probe-run-dir", type=Path, help="additional run whose finished cells replace the main run")
    parser.add_argument(
        "--split-dir", type=Path, default=None, help="frozen split dir (default <DATA_DIR>/frozen_split)"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="output folder (default <RESULTS_DIR>/axes/axis2/factory_metrics)"
    )
    args = parser.parse_args(argv)
    run_dir = default_run_dir() if args.run_dir is None else args.run_dir
    split_dir = frozen_split_dir() if args.split_dir is None else args.split_dir
    out_dir = default_factory_metrics_dir() if args.out_dir is None else args.out_dir
    write_table(factory_metrics_table(run_dir, args.probe_run_dir, split_dir), out_dir, STEM_FACTORY_METRICS)


if __name__ == "__main__":
    main()
