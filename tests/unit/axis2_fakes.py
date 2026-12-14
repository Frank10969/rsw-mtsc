from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from axes.axis2_architecture_scaling.core.cell_layout import (
    MODEL_COLUMN,
    PROBAS_FILE,
    PROBE_COLUMN,
    RUN_DIR_COLUMN,
    RUN_MODEL_COLUMN,
    SIZE_COLUMN,
    STATUS_COLUMN,
    SUMMARY_CSV_FILE,
    cell_out_dir,
)
from axes.axis2_architecture_scaling.core.factory_metrics import (
    POSTHOC_BALANCED_ACCURACY_KEY,
    POSTHOC_PREDICTION_KEY,
    RAW_BALANCED_ACCURACY_KEY,
    RAW_PREDICTION_KEY,
)
from axes.axis2_architecture_scaling.export_figure_data import POSTHOC_MATRIX_KEY, RAW_MATRIX_KEY
from lib.io import METRICS_FILE, write_json_atomic

CLASS_NAMES_KEY = "class_names"


def write_cell_metrics(run_dir: Path, model: str, train_size: int, metrics: dict[str, Any]) -> None:
    write_json_atomic(cell_out_dir(run_dir, model, train_size) / METRICS_FILE, metrics)


def write_prediction_cell(
    run_dir: Path,
    model: str,
    train_size: int,
    classes: list[str],
    y_test: np.ndarray,
    y_pred_raw: np.ndarray,
    y_pred_posthoc: np.ndarray,
) -> None:
    cell_dir = cell_out_dir(run_dir, model, train_size)
    cell_dir.mkdir(parents=True)
    np.savez(
        cell_dir / PROBAS_FILE,
        y_test=y_test,
        **{RAW_PREDICTION_KEY: y_pred_raw, POSTHOC_PREDICTION_KEY: y_pred_posthoc},
    )
    labels = np.arange(len(classes))
    metrics = {
        CLASS_NAMES_KEY: classes,
        RAW_MATRIX_KEY: confusion_matrix(y_test, y_pred_raw, labels=labels).tolist(),
        POSTHOC_MATRIX_KEY: confusion_matrix(y_test, y_pred_posthoc, labels=labels).tolist(),
        RAW_BALANCED_ACCURACY_KEY: float(balanced_accuracy_score(y_test, y_pred_raw)),
        POSTHOC_BALANCED_ACCURACY_KEY: float(balanced_accuracy_score(y_test, y_pred_posthoc)),
    }
    write_cell_metrics(run_dir, model, train_size, metrics)


def cell_row(run_dir: Path, model: str, train_size: int, status: str) -> dict[str, Any]:
    return {
        MODEL_COLUMN: model,
        SIZE_COLUMN: train_size,
        STATUS_COLUMN: status,
        PROBE_COLUMN: False,
        RUN_MODEL_COLUMN: model,
        RUN_DIR_COLUMN: str(run_dir),
    }


def write_summary(run_dir: Path, train_size: int, statuses: dict[str, str]) -> None:
    rows = [
        {MODEL_COLUMN: model, SIZE_COLUMN: train_size, STATUS_COLUMN: status} for model, status in statuses.items()
    ]
    pd.DataFrame(rows).to_csv(run_dir / SUMMARY_CSV_FILE, index=False)
