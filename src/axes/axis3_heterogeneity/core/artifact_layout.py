"""File names, table names and class tags of the axis 3 outputs."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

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

MANIFEST_FILE = "manifest.json"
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


def manifest_classes(run_dir: Path, names: Iterable[str], default: Sequence[str]) -> tuple[str, ...]:
    """Return the class list shared by the manifests of the training bases.

    Parameters
    ----------
    run_dir : Path
        Run folder with one subfolder per training base.
    names : iterable of str
        Training base ids to read.
    default : sequence of str
        Class list for a missing manifest or a manifest without classes.

    Returns
    -------
    tuple of str
        Common class list. ``default`` if ``names`` is empty.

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
        found.add(tuple(payload.get(CLASSES_KEY) or default))
    if len(found) > 1:
        raise ValueError(f"{run_dir}: mixed class lists {sorted(found)}")
    return found.pop() if found else tuple(default)
