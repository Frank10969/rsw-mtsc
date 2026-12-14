"""Test metrics per factory of the axis 2 architectures at the largest size."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from axes.axis2_architecture_scaling.core.cell_layout import (
    METRICS_FILE,
    MODEL_COLUMN,
    PROBAS_FILE,
    PROBE_COLUMN,
    RUN_DIR_COLUMN,
    RUN_MODEL_COLUMN,
    SIZE_COLUMN,
    cell_out_dir,
    load_test_meta_rows,
)
from axes.axis2_architecture_scaling.core.model_groups import POSTHOC_EXCLUDED_MODELS
from axes.axis2_architecture_scaling.core.summary_table import effective_value, is_ok, read_cells
from lib import paths
from lib.columns import FACTORY_COLUMN
from lib.evaluation.metrics import metric_record
from lib.io import read_json
from lib.logging_setup import get_logger
from lib.splits.axis2.subsample_creation import TRAIN_SIZES
from lib.splits.factory_data import CRITICAL_ERROR_LABEL

logger = get_logger(__name__)

# architectures compared at the largest training size
CRITICAL_ERROR_ORDER = ("tabpfn_icl", "hybrid", "litemv", "quant", "fcnn")
LARGEST_TRAIN_SIZE = TRAIN_SIZES[-1]
STEM_FACTORY_METRICS = "a2_factory_metrics_1m"
FACTORY_METRICS_SUBDIR = "factory_metrics"
TOTAL_FACTORY = "total"
BALANCED_ACCURACY_COLUMN = "balanced_accuracy"
SUPPORT_COLUMN = f"support_{CRITICAL_ERROR_LABEL.replace(' ', '_')}"
FACTORY_RECALL_COLUMN = f"recall_{CRITICAL_ERROR_LABEL.replace(' ', '_')}"
RAW_PREDICTION_KEY = "y_pred_test"
POSTHOC_PREDICTION_KEY = "y_pred_test_posthoc"
RAW_BALANCED_ACCURACY_KEY = "test_balanced_accuracy"
POSTHOC_BALANCED_ACCURACY_KEY = "posthoc_test_balanced_accuracy"
TOTAL_ROW_TOLERANCE = 1e-6


def default_factory_metrics_dir() -> Path:
    """Return the default output directory of the factory metrics."""
    return paths.results_dir() / "axes" / "axis2" / FACTORY_METRICS_SUBDIR


def effective_predictions(cell_dir: Path, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Return test labels and the predictions behind the effective metrics.

    Post-hoc-excluded models keep their raw predictions, all other models use the post-hoc ones.
    """
    key = RAW_PREDICTION_KEY if model in POSTHOC_EXCLUDED_MODELS else POSTHOC_PREDICTION_KEY
    with np.load(cell_dir / PROBAS_FILE) as data:
        return np.asarray(data["y_test"]), np.asarray(data[key])


def factory_record(factory: str, y_test: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """Return Balanced Accuracy and the Critical Error cases and recall."""
    matrix = confusion_matrix(y_test, y_pred, labels=np.arange(len(classes)))
    record = metric_record(factory, matrix, classes)
    critical_error = record["per_defect_group"][CRITICAL_ERROR_LABEL]
    return {
        SUPPORT_COLUMN: critical_error["support"],
        BALANCED_ACCURACY_COLUMN: record["metrics"]["balanced_accuracy"],
        FACTORY_RECALL_COLUMN: critical_error["recall"],
    }


def check_total_row(model: str, total: float, metrics: dict[str, Any]) -> None:
    """Raise if the total Balanced Accuracy misses the effective cell value."""
    raw = float(metrics.get(RAW_BALANCED_ACCURACY_KEY, math.nan))
    posthoc = float(metrics.get(POSTHOC_BALANCED_ACCURACY_KEY, math.nan))
    expected = effective_value(model, raw, posthoc)
    # a missing key gives NaN and fails the comparison as well
    if not math.isclose(total, expected, rel_tol=0.0, abs_tol=TOTAL_ROW_TOLERANCE):
        raise ValueError(f"{model}: total balanced_accuracy {total!r} differs from {expected!r} in {METRICS_FILE}")


def cell_rows(cell: pd.Series, factories: pd.Series) -> list[dict[str, Any]]:
    """Return one row per factory and one total row of a finished cell.

    Parameters
    ----------
    cell : Series
        Finished cell row from ``read_cells``.
    factories : Series
        Factory code per test weld in test row order.

    Returns
    -------
    list of dict
        Per-factory and total metric records of the cell.

    Raises
    ------
    ValueError
        If test predictions and test metadata differ in length, or the total Balanced Accuracy differs
        from the effective value in ``metrics.json``.
    """
    model = cell[MODEL_COLUMN]
    cell_dir = cell_out_dir(cell[RUN_DIR_COLUMN], cell[RUN_MODEL_COLUMN], cell[SIZE_COLUMN])
    y_test, y_pred = effective_predictions(cell_dir, model)
    # predictions and test metadata are joined by row order only
    if len(y_test) != len(factories):
        raise ValueError(f"{model}: {len(y_test)} test predictions but {len(factories)} test metadata rows")
    metrics = read_json(cell_dir / METRICS_FILE) or {}
    classes = list(metrics["class_names"])

    masks = [(factory, (factories == factory).to_numpy()) for factory in sorted(factories.unique())]
    masks.append((TOTAL_FACTORY, np.ones(len(factories), dtype=bool)))
    identity = {MODEL_COLUMN: model, PROBE_COLUMN: cell[PROBE_COLUMN]}
    rows = [
        {**identity, FACTORY_COLUMN: factory, **factory_record(factory, y_test[mask], y_pred[mask], classes)}
        for factory, mask in masks
    ]
    check_total_row(model, rows[-1][BALANCED_ACCURACY_COLUMN], metrics)
    return rows


def factory_metrics_table(
    run_dir: str | Path, probe_run_dir: str | Path | None, split_dir: str | Path
) -> pd.DataFrame:
    """Return the test metrics per factory of each architecture at 1M welds.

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
        ``support_Critical_Error``, ``balanced_accuracy`` and ``recall_Critical_Error``.
        Architectures without a finished cell are left out.
    """
    factories = load_test_meta_rows(split_dir)[FACTORY_COLUMN]
    cells = read_cells(Path(run_dir), Path(probe_run_dir) if probe_run_dir is not None else None)
    rows: list[dict[str, Any]] = []
    for model in CRITICAL_ERROR_ORDER:
        matches = cells[(cells[MODEL_COLUMN] == model) & (cells[SIZE_COLUMN] == LARGEST_TRAIN_SIZE)]
        if matches.empty or not is_ok(matches.iloc[0]):
            logger.warning("No finished %s cell at the largest training size", model)
            continue
        rows.extend(cell_rows(matches.iloc[0], factories))
    return pd.DataFrame(rows)
