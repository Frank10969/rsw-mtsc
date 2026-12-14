"""Metric tables and run summary built from axis 2 cell outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import label_binarize

from axes.axis2_architecture_scaling.core.cell_layout import (
    METRICS_FILE,
    MODEL_COLUMN,
    PROBAS_FILE,
    PROBE_COLUMN,
    RUN_DIR_COLUMN,
    RUN_MODEL_COLUMN,
    RUN_STATUS_FILE,
    SIZE_COLUMN,
    STATUS_COLUMN,
    SUMMARY_CSV_FILE,
    cell_out_dir,
    load_run_status,
)
from axes.axis2_architecture_scaling.core.model_groups import (
    DEFAULT_MECHANISM,
    EFFECTIVE_MECHANISM,
    POSTHOC_EXCLUDED_MODELS,
    PROBABILITY_FREE_MODELS,
)
from lib.constants import MB_PER_GB
from lib.evaluation.metrics import (
    aggregate_metrics_from_confusion_matrix,
    class_averaged_brier,
    classwise_ece,
    metrics_from_confusion_matrix,
    safe_roc_auc,
)
from lib.io import read_json
from lib.logging_setup import get_logger
from lib.runlog import now_iso

logger = get_logger(__name__)

MetricsByCell = dict[tuple[str, int], dict[str, Any] | None]

IDENTITY_COLUMNS = ("model", "train_size")
STATUS_COLUMNS = ("status", "error_type")
STATUS_OK = "ok"
POSTHOC_METRIC_COLUMNS = (
    "posthoc_test_balanced_accuracy",
    "posthoc_test_f1_macro",
    "posthoc_test_f1_weighted",
    "posthoc_test_mcc",
    "posthoc_time_s",
)
MEMORY_COLUMNS = ("peak_ram_mb", "peak_vram_mb", "peak_vram_reserved_mb")
METRIC_COLUMNS = (
    "test_f1_macro",
    "test_balanced_accuracy",
    "test_worst_class_recall",
    "test_n_predicted_classes",
    "test_mcc",
    "generalization_gap_balanced_accuracy",
    "generalization_gap_mcc",
    "test_f1_weighted",
    "generalization_gap_f1_macro",
    "test_accuracy",
    "test_roc_auc_macro",
    "train_time_s",
    "predict_time_s",
    *MEMORY_COLUMNS,
    *POSTHOC_METRIC_COLUMNS,
)

POSTHOC_ERROR_COLUMN = "posthoc_error"

PROBABILITY_STATES = (("", "y_proba_test"), ("ccv_", "y_proba_test_ccv"), ("posthoc_", "y_proba_test_posthoc"))

SUPPRESSED_FIELDS = ("roc_auc_ovo", "roc_auc_weighted", "roc_auc_macro")

EFFECTIVE_BALANCED_ACCURACY_COLUMN = "effective_balanced_accuracy"
EFFECTIVE_MECHANISM_COLUMN = "effective_mechanism"
EFFECTIVE_METRICS = ("balanced_accuracy", "f1_macro", "mcc")
POSTHOC_GENERALIZATION_GAP_COLUMNS = tuple(f"generalization_gap_posthoc_{metric}" for metric in EFFECTIVE_METRICS)
EFFECTIVE_METRIC_COLUMNS = tuple(f"effective_{metric}" for metric in EFFECTIVE_METRICS)
DERIVED_COLUMNS = (
    POSTHOC_ERROR_COLUMN,
    *POSTHOC_GENERALIZATION_GAP_COLUMNS,
    *EFFECTIVE_METRIC_COLUMNS,
    EFFECTIVE_MECHANISM_COLUMN,
)
TABLE_COLUMNS = IDENTITY_COLUMNS + STATUS_COLUMNS + METRIC_COLUMNS + DERIVED_COLUMNS

LONG_TABLE_COLUMNS = ("model", "train_size", "status", "metric", "value")
CONFUSION_METRIC_TEMPLATE = "{prefix}confusion_true_{true}_pred_{pred}"
CONFUSION_MATRIX_KEYS = (
    ("", "confusion_matrix"),
    ("posthoc_", "posthoc_confusion_matrix"),
    ("train_", "train_confusion_matrix"),
)
AGGREGATE_PREFIX = {"": "test_", "posthoc_": "posthoc_test_", "train_": "train_"}
GENERALIZATION_GAP_METRICS = ("balanced_accuracy", "mcc")

BEST_MODEL_METRIC = "test_balanced_accuracy"


def discover_cell_records(run_dir: Path) -> list[dict]:
    """Return run status records sorted by train size and model."""
    data = load_run_status(run_dir / RUN_STATUS_FILE)
    return sorted(data.values(), key=lambda r: (int(r["train_size"]), r["model"]))


def load_cell_metrics(run_dir: Path, model: str, train_size: int) -> dict | None:
    """Load the metrics file of a cell, or None if it is missing."""
    path = cell_out_dir(run_dir, model, train_size) / METRICS_FILE
    if not path.exists():
        logger.warning("cell %s@%d: status ok, %s missing: %s", model, train_size, METRICS_FILE, path)
        return None
    return read_json(path)


def soft_metrics_of_state(prefix: str, y_test: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Return ROC AUC, PR AUC, classwise ECE and Brier of one state.

    Parameters
    ----------
    prefix : {"", "ccv_", "posthoc_"}
        Key prefix of the probability state.
    y_test : ndarray of shape (n_samples,)
        Encoded test labels.
    proba : ndarray of shape (n_samples, n_classes)
        Test probabilities, columns in label-code order.

    Returns
    -------
    soft : dict of str to float
        Macro ROC AUC, macro PR AUC, classwise ECE and Brier score, keys prefixed with ``prefix``.
    """
    return {
        f"{prefix}test_roc_auc_macro": safe_roc_auc(y_test, proba, "ovr", "macro"),
        f"{prefix}test_pr_auc_macro": safe_pr_auc_macro(y_test, proba),
        f"{prefix}test_classwise_ece": float(classwise_ece(y_test, proba)),
        f"{prefix}test_brier": float(class_averaged_brier(y_test, proba)),
    }


def derived_soft_metrics(run_dir: Path, model: str, train_size: int) -> dict[str, float]:
    """Compute probability-based test metrics from the stored arrays of a cell.

    For raw, ``ccv_`` and ``posthoc_`` probabilities: macro ROC AUC, macro PR AUC, classwise ECE and Brier
    score. Empty for probability-free models and for missing or unreadable arrays.
    """
    if model in PROBABILITY_FREE_MODELS:
        return {}
    path = cell_out_dir(run_dir, model, train_size) / PROBAS_FILE
    if not path.exists():
        return {}
    soft: dict[str, float] = {}
    try:
        with np.load(path) as data:
            if "y_test" not in data:
                return {}
            y_test = data["y_test"]
            for prefix, key in PROBABILITY_STATES:
                if key in data:
                    soft.update(soft_metrics_of_state(prefix, y_test, data[key]))
    except (OSError, ValueError) as exc:
        logger.warning("cell %s@%d: soft metrics unavailable (%s)", model, train_size, exc)
        return {}
    return soft


def safe_pr_auc_macro(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Return macro PR AUC over the classes present in ``y_true``, or NaN.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        Encoded labels.
    proba : ndarray of shape (n_samples, n_classes)
        Class probabilities, columns in label-code order.
    """
    try:
        present = np.unique(y_true)
        binary = label_binarize(y_true, classes=present)
        return float(average_precision_score(binary, proba[:, present], average="macro"))
    except (ValueError, IndexError):
        return float("nan")


def stored_matrices(metrics: dict) -> list[tuple[str, list, list]]:
    """Return ``(prefix, matrix, class_names)`` for each stored confusion matrix."""
    class_names = metrics.get("class_names") or []
    if not class_names:
        return []
    return [(prefix, metrics[key], class_names) for prefix, key in CONFUSION_MATRIX_KEYS if metrics.get(key)]


def derived_class_metrics(metrics: dict) -> dict[str, float]:
    """Derive per-class metrics, aggregates and gaps from confusion matrices.

    Generalization gaps are train minus test, for raw and post-hoc test metrics.
    """
    derived: dict[str, float] = {}
    for prefix, matrix, class_names in stored_matrices(metrics):
        f1, precision, recall = metrics_from_confusion_matrix(matrix)
        for index, name in enumerate(class_names):
            derived[f"{prefix}f1_{name}"] = float(f1[index])
            derived[f"{prefix}precision_{name}"] = float(precision[index])
            derived[f"{prefix}recall_{name}"] = float(recall[index])
        if not prefix:
            for index, name in enumerate(class_names):
                derived[f"support_{name}"] = float(np.asarray(matrix, dtype=float)[index].sum())
        for key, value in aggregate_metrics_from_confusion_matrix(matrix).items():
            derived[f"{AGGREGATE_PREFIX[prefix]}{key}"] = value
    for key in GENERALIZATION_GAP_METRICS:
        train, test = derived.get(f"train_{key}"), derived.get(f"test_{key}")
        if train is not None and test is not None:
            derived[f"generalization_gap_{key}"] = train - test
    for key in EFFECTIVE_METRICS:
        train, posthoc = derived.get(f"train_{key}"), derived.get(f"posthoc_test_{key}")
        if train is not None and posthoc is not None:
            derived[f"generalization_gap_posthoc_{key}"] = train - posthoc
    return derived


def scalar_metric_fields(metrics: dict) -> dict[str, Any]:
    """Return scalar metric fields, with stored values overriding derived ones."""
    scalars = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float, bool, str)) and key not in SUPPRESSED_FIELDS
    }
    return {**derived_class_metrics(metrics), **scalars}


def load_cells_metrics(records: list[dict], run_dir: Path) -> MetricsByCell:
    """Load ``metrics.json`` once per ok cell in ``records``."""
    return {
        (record["model"], int(record["train_size"])): (
            load_cell_metrics(run_dir, record["model"], int(record["train_size"]))
            if record["status"] == "ok"
            else None
        )
        for record in records
    }


def cell_fields(
    run_dir: Path,
    record: dict,
    *,
    metrics_by_cell: MetricsByCell | None = None,
) -> tuple[dict | None, dict]:
    """Return metrics and flat fields of a cell, or ``(None, {})`` unless ok."""
    if record["status"] != "ok":
        return None, {}
    model, train_size = record["model"], int(record["train_size"])
    key = (model, train_size)
    metrics = (
        metrics_by_cell[key]
        if metrics_by_cell is not None and key in metrics_by_cell
        else load_cell_metrics(run_dir, model, train_size)
    )
    if metrics is None:
        return None, {}
    return metrics, {**derived_soft_metrics(run_dir, model, train_size), **scalar_metric_fields(metrics)}


def effective_value(model: str, raw: float, posthoc: float) -> float:
    """Return the raw value for post-hoc-excluded models, else the post-hoc value."""
    return raw if model in POSTHOC_EXCLUDED_MODELS else posthoc


def read_cells(run_dir: Path, probe_run_dir: Path | None) -> pd.DataFrame:
    """Return the run cells, finished probe cells replacing main-run rows.

    Parameters
    ----------
    run_dir : Path
        Axis 2 run directory with ``summary.csv``.
    probe_run_dir : Path or None
        Additional run directory, for example one cell rerun without time limit. Its finished cells are flagged
        as probe. None uses the main run only.

    Returns
    -------
    DataFrame
        One row per cell with the summary columns, ``probe``, the run-table model key and the run directory.
    """
    runs = [(run_dir, False)] + ([(probe_run_dir, True)] if probe_run_dir is not None else [])
    tables = []
    for directory, probe in runs:
        table = pd.read_csv(Path(directory) / SUMMARY_CSV_FILE)
        if probe:
            table = table[table[STATUS_COLUMN] == STATUS_OK]
        table[RUN_MODEL_COLUMN] = table[MODEL_COLUMN]
        table[RUN_DIR_COLUMN] = str(directory)
        table[PROBE_COLUMN] = probe
        tables.append(table)
    cells = pd.concat(tables, ignore_index=True)
    return cells.drop_duplicates([MODEL_COLUMN, SIZE_COLUMN], keep="last").reset_index(drop=True)


def is_ok(row: pd.Series) -> bool:
    """Return whether the cell has a result."""
    return bool(row[STATUS_COLUMN] == STATUS_OK)


def build_metric_table(
    records: list[dict],
    run_dir: Path,
    *,
    metrics_by_cell: MetricsByCell | None = None,
) -> pd.DataFrame:
    """Build the wide metric table, one row per cell.

    Parameters
    ----------
    records : list of dict
        Run status records.
    run_dir : Path
        Run directory.
    metrics_by_cell : dict, default=None
        Optional preloaded ``metrics.json`` mapping keyed by ``(model, train_size)``.

    Returns
    -------
    table : DataFrame
        Identity, status, metric and derived columns, any further scalar fields in sorted order, and a
        ``<column>_text`` column per memory column. Sorted by train size and model.

    Notes
    -----
    ``effective_*`` columns hold the metric under the imbalance mechanism each model is evaluated with.
    """
    loaded = [(record, *cell_fields(run_dir, record, metrics_by_cell=metrics_by_cell)) for record in records]
    extra_columns = sorted({key for _, _, fields in loaded for key in fields} - set(TABLE_COLUMNS))

    rows = []
    for record, metrics, fields in loaded:
        model, train_size = record["model"], int(record["train_size"])
        row = {
            "model": model,
            "train_size": train_size,
            "status": record["status"],
            "error_type": record.get("error_type"),
        }
        for key in (*METRIC_COLUMNS, *POSTHOC_GENERALIZATION_GAP_COLUMNS, *extra_columns):
            row[key] = fields[key] if key in fields else float("nan")
        row[POSTHOC_ERROR_COLUMN] = metrics.get(POSTHOC_ERROR_COLUMN) if metrics is not None else None
        for metric in EFFECTIVE_METRICS:
            row[f"effective_{metric}"] = effective_value(model, row[f"test_{metric}"], row[f"posthoc_test_{metric}"])
        row[EFFECTIVE_MECHANISM_COLUMN] = EFFECTIVE_MECHANISM.get(model, DEFAULT_MECHANISM)
        rows.append(row)
    table = pd.DataFrame(rows, columns=[*TABLE_COLUMNS, *extra_columns])
    for column in MEMORY_COLUMNS:
        table[f"{column}_text"] = table[column].map(format_memory)
    return table.sort_values(["train_size", "model"], kind="stable").reset_index(drop=True)


def confusion_entries(metrics: dict) -> dict[str, float]:
    """Flatten the stored confusion matrices into named counts."""
    entries: dict[str, float] = {}
    for prefix, matrix, class_names in stored_matrices(metrics):
        for true_index, matrix_row in enumerate(matrix):
            for pred_index, count in enumerate(matrix_row):
                name = CONFUSION_METRIC_TEMPLATE.format(
                    prefix=prefix, true=class_names[true_index], pred=class_names[pred_index]
                )
                entries[name] = float(count)
    return entries


def build_long_table(
    metric_table: pd.DataFrame,
    run_dir: Path,
    *,
    metrics_by_cell: MetricsByCell | None = None,
) -> pd.DataFrame:
    """Build the long table with one row per cell and metric.

    Numeric columns of ``metric_table`` and all confusion counts become rows. String columns are left out.
    """
    cells: list[tuple[pd.Series, dict[str, Any], dict[str, float]]] = []
    for _, table_row in metric_table.iterrows():
        model, train_size, status = table_row["model"], int(table_row["train_size"]), table_row["status"]
        key = (model, train_size)
        # only ok cells have stored confusion matrices
        # preloaded metrics win over a read from disk
        if status != "ok":
            metrics = None
        elif metrics_by_cell is not None and key in metrics_by_cell:
            metrics = metrics_by_cell[key]
        else:
            metrics = load_cell_metrics(run_dir, model, train_size)
        identity = {"model": model, "train_size": train_size, "status": status}
        counts = confusion_entries(metrics) if metrics is not None else {}
        cells.append((table_row, identity, counts))
    # union of names, so every cell gets the same metric rows
    confusion_names = sorted({name for _, _, counts in cells for name in counts})

    scalar_columns = [
        column
        for column in metric_table.columns
        if column not in IDENTITY_COLUMNS
        and column not in STATUS_COLUMNS
        and column != POSTHOC_ERROR_COLUMN
        and not metric_table[column].map(lambda value: isinstance(value, str)).any()
    ]

    rows: list[dict[str, Any]] = []
    for table_row, identity, counts in cells:
        for column in scalar_columns:
            rows.append({**identity, "metric": column, "value": table_row[column]})
        for name in confusion_names:
            # cells without these counts still get a row
            rows.append({**identity, "metric": name, "value": counts.get(name, float("nan"))})
    return pd.DataFrame(rows, columns=list(LONG_TABLE_COLUMNS))


def status_counts(metric_table: pd.DataFrame) -> dict[str, int]:
    """Count cells per status."""
    return {str(k): int(v) for k, v in metric_table["status"].value_counts().items()}


def best_model_per_size(metric_table: pd.DataFrame, metric: str = BEST_MODEL_METRIC) -> dict[int, str | None]:
    """Return the best ok model per train size by a metric, or None if unscored."""
    best: dict[int, str | None] = {}
    for size, group in metric_table.groupby("train_size"):
        ok = group[group["status"] == "ok"]
        if ok.empty or ok[metric].isna().all():
            best[int(size)] = None
        else:
            best[int(size)] = str(ok.loc[ok[metric].idxmax(), "model"])
    return best


def format_memory(value: float | None) -> str | None:
    """Format megabytes as an MB or GB string, or None for missing values."""
    if pd.isna(value):
        return None
    return f"{value / MB_PER_GB:.1f} GB" if value >= MB_PER_GB else f"{value:.0f} MB"


def build_summary(metric_table: pd.DataFrame) -> dict:
    """Return run-level status counts, best models per size and coverage."""
    effective_best = best_model_per_size(metric_table, EFFECTIVE_BALANCED_ACCURACY_COLUMN)
    return {
        "generated_at": now_iso(),
        "n_cells": len(metric_table),
        "status_counts": status_counts(metric_table),
        "best_model_by_size": {str(k): v for k, v in best_model_per_size(metric_table).items()},
        "best_model_by_size_effective": {str(k): v for k, v in effective_best.items()},
        "n_candidates_by_size": {
            str(size): int(group[EFFECTIVE_BALANCED_ACCURACY_COLUMN].notna().sum())
            for size, group in metric_table.groupby("train_size")
        },
        "effective_view_coverage": (
            float(metric_table[EFFECTIVE_BALANCED_ACCURACY_COLUMN].notna().mean()) if len(metric_table) else 0.0
        ),
    }
