from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import label_binarize

from axes.axis2_architecture_scaling.core.cell_layout import (
    METRICS_FILE,
    PROBAS_FILE,
    RUN_STATUS_FILE,
    cell_out_dir,
    load_run_status,
)
from axes.axis2_architecture_scaling.core.model_groups import BASELINE_MODELS, POSTHOC_EXCLUDED_MODELS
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

IDENTITY_COLUMNS = ("model", "train_size")
STATUS_COLUMNS = ("status", "error_type")
POSTHOC_METRIC_COLUMNS = (
    "posthoc_test_balanced_accuracy",
    "posthoc_test_f1_macro",
    "posthoc_test_f1_weighted",
    "posthoc_test_mcc",
    "posthoc_time_s",
)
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
    "peak_ram_mb",
    "peak_vram_mb",
    "peak_vram_reserved_mb",
    *POSTHOC_METRIC_COLUMNS,
)

POSTHOC_ERROR_COLUMN = "posthoc_error"
VAL_PROBABILITIES_ERROR_COLUMN = "val_probabilities_error"

PROBABILITY_STATES = (("", "y_proba_test"), ("ccv_", "y_proba_test_ccv"), ("posthoc_", "y_proba_test_posthoc"))
PROBABILITY_FREE_MODELS = ("hybrid",)

SUPPRESSED_FIELDS = ("roc_auc_ovo", "roc_auc_weighted", "roc_auc_macro")

MEMORY_COLUMNS = ("peak_ram_mb", "peak_vram_mb", "peak_vram_reserved_mb")
EFFECTIVE_BALANCED_ACCURACY_COLUMN = "effective_balanced_accuracy"
EFFECTIVE_MECHANISM_COLUMN = "effective_mechanism"
EFFECTIVE_METRICS = ("balanced_accuracy", "f1_macro", "mcc")
POSTHOC_GENERALIZATION_GAP_COLUMNS = tuple(f"generalization_gap_posthoc_{metric}" for metric in EFFECTIVE_METRICS)
EFFECTIVE_METRIC_COLUMNS = tuple(f"effective_{metric}" for metric in EFFECTIVE_METRICS)
EFFECTIVE_GENERALIZATION_GAP_METRICS = ("f1_macro",)
EFFECTIVE_GENERALIZATION_GAP_COLUMNS = tuple(
    f"effective_generalization_gap_{metric}" for metric in EFFECTIVE_GENERALIZATION_GAP_METRICS
)
DERIVED_COLUMNS = (
    POSTHOC_ERROR_COLUMN,
    VAL_PROBABILITIES_ERROR_COLUMN,
    *POSTHOC_GENERALIZATION_GAP_COLUMNS,
    *EFFECTIVE_METRIC_COLUMNS,
    *EFFECTIVE_GENERALIZATION_GAP_COLUMNS,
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

EFFECTIVE_MECHANISM = {
    "tabpfn_icl": "native bal_on",
    "hybrid": "raw hard-voting",
    **dict.fromkeys(BASELINE_MODELS, "none (floor)"),
}
DEFAULT_MECHANISM = "CCV+p2p"
BEST_MODEL_METRIC = "test_balanced_accuracy"


def discover_cell_records(run_dir: Path) -> list[dict]:
    data = load_run_status(run_dir / RUN_STATUS_FILE)
    return sorted(data.values(), key=lambda r: (int(r["train_size"]), r["model"]))


def load_cell_metrics(run_dir: Path, model: str, train_size: int) -> dict | None:
    path = cell_out_dir(run_dir, model, train_size) / METRICS_FILE
    if not path.exists():
        logger.warning("cell %s@%d: status ok but %s missing at %s", model, train_size, METRICS_FILE, path)
        return None
    return read_json(path)


def val_probabilities_error(run_dir: Path, model: str, train_size: int) -> str | None:
    path = cell_out_dir(run_dir, model, train_size) / PROBAS_FILE
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=True) as data:
            return str(data["val_probabilities_error"]) if "val_probabilities_error" in data else None
    except (OSError, ValueError) as exc:
        logger.warning("cell %s@%d: %s unreadable (%s)", model, train_size, PROBAS_FILE, exc)
        return None


def derived_soft_metrics(run_dir: Path, model: str, train_size: int) -> dict[str, float]:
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
                if key not in data:
                    continue
                proba = data[key]
                soft[f"{prefix}test_roc_auc_macro"] = safe_roc_auc(y_test, proba, "ovr", "macro")
                soft[f"{prefix}test_pr_auc_macro"] = safe_pr_auc_macro(y_test, proba)
                soft[f"{prefix}test_classwise_ece"] = float(classwise_ece(y_test, proba))
                soft[f"{prefix}test_brier"] = float(class_averaged_brier(y_test, proba))
    except (OSError, ValueError) as exc:
        logger.warning("cell %s@%d: soft metrics unavailable (%s)", model, train_size, exc)
        return {}
    return soft


def safe_pr_auc_macro(y_true: np.ndarray, proba: np.ndarray) -> float:
    try:
        present = np.unique(y_true)
        binary = label_binarize(y_true, classes=present)
        return float(average_precision_score(binary, proba[:, present], average="macro"))
    except (ValueError, IndexError):
        return float("nan")


def stored_matrices(metrics: dict) -> list[tuple[str, list, list]]:
    class_names = metrics.get("class_names") or []
    if not class_names:
        return []
    return [(prefix, metrics[key], class_names) for prefix, key in CONFUSION_MATRIX_KEYS if metrics.get(key)]


def derived_class_metrics(metrics: dict) -> dict[str, float]:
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
    scalars = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float, bool, str)) and key not in SUPPRESSED_FIELDS
    }
    return {**derived_class_metrics(metrics), **scalars}


def cell_fields(run_dir: Path, record: dict) -> tuple[dict | None, dict]:
    if record["status"] != "ok":
        return None, {}
    model, train_size = record["model"], int(record["train_size"])
    metrics = load_cell_metrics(run_dir, model, train_size)
    if metrics is None:
        return None, {}
    return metrics, {**derived_soft_metrics(run_dir, model, train_size), **scalar_metric_fields(metrics)}


def effective_value(model: str, raw: float, posthoc: float) -> float:
    return raw if model in POSTHOC_EXCLUDED_MODELS else posthoc


def build_metric_table(records: list[dict], run_dir: Path) -> pd.DataFrame:
    loaded = [(record, *cell_fields(run_dir, record)) for record in records]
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
        row[VAL_PROBABILITIES_ERROR_COLUMN] = (metrics or {}).get(VAL_PROBABILITIES_ERROR_COLUMN) or (
            val_probabilities_error(run_dir, model, train_size)
        )
        for metric in EFFECTIVE_METRICS:
            row[f"effective_{metric}"] = effective_value(model, row[f"test_{metric}"], row[f"posthoc_test_{metric}"])
        for metric in EFFECTIVE_GENERALIZATION_GAP_METRICS:
            train = row.get(f"train_{metric}", float("nan"))
            row[f"effective_generalization_gap_{metric}"] = train - row[f"effective_{metric}"]
        row[EFFECTIVE_MECHANISM_COLUMN] = EFFECTIVE_MECHANISM.get(model, DEFAULT_MECHANISM)
        rows.append(row)
    table = pd.DataFrame(rows, columns=[*TABLE_COLUMNS, *extra_columns])
    for column in MEMORY_COLUMNS:
        table[f"{column}_text"] = table[column].map(format_memory)
    return table.sort_values(["train_size", "model"], kind="stable").reset_index(drop=True)


def confusion_entries(metrics: dict) -> dict[str, float]:
    entries: dict[str, float] = {}
    for prefix, matrix, class_names in stored_matrices(metrics):
        for true_index, matrix_row in enumerate(matrix):
            for pred_index, count in enumerate(matrix_row):
                name = CONFUSION_METRIC_TEMPLATE.format(
                    prefix=prefix, true=class_names[true_index], pred=class_names[pred_index]
                )
                entries[name] = float(count)
    return entries


def build_long_table(metric_table: pd.DataFrame, run_dir: Path) -> pd.DataFrame:
    per_cell: list[tuple[dict[str, Any], dict[str, float]]] = []
    for _, table_row in metric_table.iterrows():
        model, train_size, status = table_row["model"], int(table_row["train_size"]), table_row["status"]
        metrics = load_cell_metrics(run_dir, model, train_size) if status == "ok" else None
        per_cell.append(
            (
                {"model": model, "train_size": train_size, "status": status},
                confusion_entries(metrics) if metrics is not None else {},
            )
        )
    confusion_names = sorted({name for _, entries in per_cell for name in entries})

    scalar_columns = [
        column
        for column in metric_table.columns
        if column not in IDENTITY_COLUMNS
        and column not in STATUS_COLUMNS
        and column != POSTHOC_ERROR_COLUMN
        and not metric_table[column].map(lambda value: isinstance(value, str)).any()
    ]

    rows: list[dict[str, Any]] = []
    for (identity, entries), (_, table_row) in zip(per_cell, metric_table.iterrows()):
        for column in scalar_columns:
            rows.append({**identity, "metric": column, "value": table_row[column]})
        for name in confusion_names:
            rows.append({**identity, "metric": name, "value": entries.get(name, float("nan"))})
    return pd.DataFrame(rows, columns=list(LONG_TABLE_COLUMNS))


def status_counts(metric_table: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in metric_table["status"].value_counts().items()}


def best_model_per_size(metric_table: pd.DataFrame, metric: str = BEST_MODEL_METRIC) -> dict[int, str | None]:
    best: dict[int, str | None] = {}
    for size, group in metric_table.groupby("train_size"):
        ok = group[group["status"] == "ok"]
        if ok.empty or ok[metric].isna().all():
            best[int(size)] = None
        else:
            best[int(size)] = str(ok.loc[ok[metric].idxmax(), "model"])
    return best


def format_memory(value: float | None) -> str | None:
    if pd.isna(value):
        return None
    return f"{value / MB_PER_GB:.1f} GB" if value >= MB_PER_GB else f"{value:.0f} MB"


def build_summary(metric_table: pd.DataFrame) -> dict:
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
