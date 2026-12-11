"""File names, table names and class tags of the axis 3 outputs.

Also reads the classes from manifests and scores confusion counts.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lib.evaluation.metrics import aggregate_metrics_from_confusion_matrix, metrics_from_confusion_matrix
from lib.run_status import MANIFEST_FILE as MANIFEST_FILE
from lib.splits.axis3 import FOUR_CLASSES

COMPARISON_METRICS = ("balanced_accuracy", "f1_macro", "mcc")

POOLED_SUBDIR = "pooled"
MODEL_TABLE = "per_model_metrics"
LEVEL_TABLE = "pooled_level_metrics"
CONFUSION_TABLE = "confusion_matrices"
COMPARISON_TABLE = "level_comparisons"
DLO_CRITICAL_ERROR_TABLE = "dlo_critical_error_recall"

RUN_COMPARISON_SUBDIR = "run_comparison"
RUN_LEVEL_COMPARISON_TABLE = "run_level_comparisons"
RUN_CLASS_COMPARISON_TABLE = "run_class_comparisons"
RUN_MODEL_DELTA_TABLE = "run_model_deltas"
RUN_COMPARISON_SUMMARY_FILE = "run_comparison.json"

CLASSES_KEY = "classes"

MODEL_SCOPE = "model"
LEVEL_SCOPE = "level"
ALL_MATERIALS = "all"

LEVEL_ORDER = ("D-HI", "D-M", "D-LO")
CLASS_TAGS = ("OK", "Burnt_Spot", "Critical_Error", "Surface_Defect")

TRUE_COLUMN = "y_true"
PROBA_PREFIX = "proba_"

PREDICTIONS_FILE = "predictions.parquet"
PREDICTIONS_TRAIN_FILE = "predictions_train.parquet"
TRAIN_BLOCK_KEY = "train"


def proba_column(class_name: str) -> str:
    """Return the probability column name for a class, spaces as underscores."""
    return f"{PROBA_PREFIX}{class_name.replace(' ', '_')}"


def resolve_pooled_dir(run_dir: Path, out_dir: str | Path | None) -> Path:
    """Return ``out_dir``, or the pooled subfolder of ``run_dir`` if it is None."""
    return Path(out_dir) if out_dir else run_dir / POOLED_SUBDIR


def tree_classes(run_dir: Path, names: Iterable[str]) -> tuple[str, ...]:
    """Return the class list shared by the manifests of the training bases.

    Parameters
    ----------
    run_dir : Path
        Run folder with one subfolder per training base.
    names : iterable of str
        Training base ids to read.

    Returns
    -------
    tuple of str
        Common class list. ``FOUR_CLASSES`` for a missing manifest, a manifest without classes
        or empty ``names``.

    Raises
    ------
    ValueError
        If a manifest is not valid JSON or the manifests list different classes.
    """
    found = set()
    for name in names:
        path = Path(run_dir) / name / MANIFEST_FILE
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: unreadable JSON ({exc})") from exc
        # missing manifest and empty class list both fall back to FOUR_CLASSES
        found.add(tuple(payload.get(CLASSES_KEY) or FOUR_CLASSES))
    # bases of one run must agree on the class list
    if len(found) > 1:
        raise ValueError(f"{run_dir}: mixed class lists {sorted(found)}")
    return found.pop() if found else tuple(FOUR_CLASSES)


CLASS_INDICES = np.arange(len(FOUR_CLASSES))


def class_indices(classes: Sequence[str]) -> NDArray[np.intp]:
    """Return the positions of ``classes`` in ``FOUR_CLASSES``."""
    return np.array([FOUR_CLASSES.index(name) for name in classes], dtype=np.intp)


def restrict_to_classes(cm: ArrayLike, indices: NDArray[np.intp]) -> NDArray[np.int64]:
    """Return the confusion submatrix over the given class indices."""
    return np.asarray(cm)[np.ix_(indices, indices)]


class CountScores(NamedTuple):
    """Aggregate metrics and per-class F1, precision and recall of one matrix."""

    aggregate: dict[str, float]
    f1: NDArray[np.float64]
    precision: NDArray[np.float64]
    recall: NDArray[np.float64]


def scores_from_counts(cm: ArrayLike) -> CountScores:
    """Compute aggregate and per-class scores from a confusion matrix."""
    f1, precision, recall = metrics_from_confusion_matrix(cm)
    return CountScores(aggregate_metrics_from_confusion_matrix(cm), f1, precision, recall)


def metrics_record(cm: ArrayLike, indices: NDArray[np.intp] = CLASS_INDICES) -> dict[str, Any]:
    """Return aggregate and per-class metrics of a confusion matrix.

    Parameters
    ----------
    cm : array-like of shape (n_classes, n_classes)
        Confusion matrix over ``FOUR_CLASSES``, rows true, columns predicted.
    indices : ndarray of int, default=CLASS_INDICES
        Classes kept before scoring.

    Returns
    -------
    dict
        ``n_test``, the aggregate metrics, and recall, precision, F1 and support per class tag.
        Classes outside ``indices`` get None.
    """
    matrix = restrict_to_classes(cm, indices)
    scores = scores_from_counts(matrix)
    f1, precision, recall = scores.f1, scores.precision, scores.recall
    support = matrix.sum(axis=1)
    record: dict[str, Any] = {"n_test": int(matrix.sum()), **scores.aggregate}
    positions = {int(index): position for position, index in enumerate(indices)}
    for index, tag in enumerate(CLASS_TAGS):
        keys = (f"recall_{tag}", f"precision_{tag}", f"f1_{tag}", f"support_{tag}")
        position = positions.get(index)
        if position is None:
            record.update(dict.fromkeys(keys))
            continue
        values = (float(recall[position]), float(precision[position]), float(f1[position]), int(support[position]))
        record.update(zip(keys, values, strict=True))
    return record
