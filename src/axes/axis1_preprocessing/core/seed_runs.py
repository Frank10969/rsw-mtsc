"""Seed reruns of the axis 1 pipelines with resumable result files."""

from __future__ import annotations

import gc
import json
import os
import platform
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef

from axes.axis1_preprocessing.core.pipelines import (
    DEFAULT_MODEL,
    PIPELINE_IDS,
    compute_factorial_effects,
    make_estimator,
    transform_train_test,
)
from axes.system_info import package_versions
from lib.io import serialize, write_text_atomic
from lib.logging_setup import get_logger
from lib.proba import chunked
from lib.runlog import log_rss, malloc_trim, now_iso
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE

logger = get_logger(__name__)

METRICS_FILE = "metrics.json"
SUMMARY_FILE = "summary.json"
PREDICTIONS_FILE = "seed_predictions.npz"

RERUN_PREFIX = "rerun_"
PRIMARY_METRICS = ("f1_macro", "balanced_accuracy", "mcc")
RERUN_SEED_KEYS = tuple(
    f"{RERUN_PREFIX}{side}_{metric}" for metric in PRIMARY_METRICS for side in ("test", "train", "generalization_gap")
)
RERUN_MATRIX_KEYS = (f"{RERUN_PREFIX}test_confusion_matrix", f"{RERUN_PREFIX}train_confusion_matrix")

EFFECT_FILES = {
    f"{RERUN_PREFIX}test_{metric}": f"factorial_effects_{RERUN_PREFIX}{metric}.json" for metric in PRIMARY_METRICS
}

MANIFEST_PACKAGES = ("numpy", "scikit-learn", "aeon", "scipy", "threadpoolctl", "numba")
BLAS_KEYS = ("internal_api", "version")

PREDICT_CHUNK_ROWS = 50_000

EstimatorFactory = Callable[[int], Any]


class AdditiveWriteError(RuntimeError):
    """Raised when a write would change or drop stored results."""

    ...


def check_extends(old: Any, new: Any, where: str) -> None:
    """Raise unless ``new`` contains ``old`` unchanged.

    Dicts in ``new`` may add keys. Lists must keep their length. Leaves must be equal.

    Parameters
    ----------
    old : object
        Stored JSON-like value.
    new : object
        Value that would replace it.
    where : str
        Location prefix for the error message.

    Raises
    ------
    AdditiveWriteError
        If a key is dropped, a type or list length changes, or a leaf value differs.
    """
    if isinstance(old, dict):
        if not isinstance(new, dict):
            raise AdditiveWriteError(f"{where}: dict would become {type(new).__name__}")
        for key, value in old.items():
            if key not in new:
                raise AdditiveWriteError(f"{where}.{key} would be dropped")
            check_extends(value, new[key], f"{where}.{key}")
    elif isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            raise AdditiveWriteError(f"{where}: list would change length or type")
        for index, (old_item, new_item) in enumerate(zip(old, new, strict=True)):
            check_extends(old_item, new_item, f"{where}[{index}]")
    elif old != new:
        raise AdditiveWriteError(f"{where}: {old!r} would become {new!r}")


def write_extension(path: Path, payload: dict[str, Any]) -> None:
    """Overwrite a JSON file only if the payload extends its content."""
    check_extends(read_json(path), payload, path.name)
    write_json_atomic(path, payload)


def default_estimator(seed: int) -> Any:
    """Return the default classifier for one seed."""
    return make_estimator(DEFAULT_MODEL, seed)


def spill(array: np.ndarray, spill_dir: Path, name: str) -> np.ndarray:
    """Save an array as ``.npy`` and return it as a read-only memmap."""
    path = spill_dir / name
    np.save(path, array)
    return np.load(path, mmap_mode="r")


def load_inputs(run_dir: Path, spill_dir: Path) -> dict[str, Any]:
    """Load the train subsample of a run and the frozen test split.

    Parameters
    ----------
    run_dir : Path
        Run directory holding the train subsample.
    spill_dir : Path
        Directory for the test tensor memmap.

    Returns
    -------
    inputs : dict
        Keys ``"X_train"``, ``"y_train"``, ``"point_train"``, ``"X_test"`` (read-only memmap), ``"y_test"``,
        ``"point_test"``, ``"classes_raw"`` (class names in label-code order) and ``"n_classes"``.
    """
    split_dir = frozen_split_dir()
    with np.load(run_dir / SUBSAMPLE_FILE) as archive:
        X_train, y_train, point_train = archive["X"], archive["y"], archive["point"].astype(str)
    with np.load(split_dir / SPLIT_TEST_FILE) as archive:
        X_test = spill(archive["X"], spill_dir, "X_test.npy")
        y_test, point_test = archive["y"], archive["point"].astype(str)
    gc.collect()
    malloc_trim()
    classes_raw = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))["classes_raw"]
    return {
        "X_train": X_train,
        "y_train": y_train,
        "point_train": point_train,
        "X_test": X_test,
        "y_test": y_test,
        "point_test": point_test,
        "classes_raw": np.array(classes_raw),
        "n_classes": len(classes_raw),
    }


def predict_chunked(estimator: Any, X: np.ndarray, method: str = "predict") -> np.ndarray:
    """Call a prediction method on row chunks to bound memory.

    Parameters
    ----------
    estimator : object
        Fitted estimator.
    X : ndarray of shape (n_samples, n_channels, n_timepoints)
        Input series.
    method : {"predict", "predict_proba"}, default="predict"
        Estimator method to call.

    Returns
    -------
    output : ndarray
        Concatenated method output over all rows.
    """
    return chunked(getattr(estimator, method), PREDICT_CHUNK_ROWS)(X)


def primary_metric(metric: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return one primary metric of the predictions.

    Parameters
    ----------
    metric : {"f1_macro", "balanced_accuracy", "mcc"}
        Metric name.
    y_true : ndarray of shape (n_samples,)
        True label codes.
    y_pred : ndarray of shape (n_samples,)
        Predicted label codes.

    Returns
    -------
    score : float
        Metric value. Macro F1 counts undefined class scores as 0.

    Raises
    ------
    ValueError
        If ``metric`` is not in ``PRIMARY_METRICS``.
    """
    if metric == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    if metric == "mcc":
        return float(matthews_corrcoef(y_true, y_pred))
    raise ValueError(f"Unknown primary metric: {metric!r}")


def seed_record(
    y_train: np.ndarray, pred_train: np.ndarray, y_test: np.ndarray, pred_test: np.ndarray, n_classes: int
) -> dict[str, Any]:
    """Return the rerun metrics and confusion matrices of one seed.

    Parameters
    ----------
    y_train : ndarray of shape (n_train,)
        True train label codes.
    pred_train : ndarray of shape (n_train,)
        Predicted train label codes.
    y_test : ndarray of shape (n_test,)
        True test label codes.
    pred_test : ndarray of shape (n_test,)
        Predicted test label codes.
    n_classes : int
        Number of classes. Sets the confusion matrix size.

    Returns
    -------
    record : dict
        Keys prefixed with ``RERUN_PREFIX``: test, train and generalization gap (train minus test) per
        primary metric, plus test and train confusion matrices as nested lists.
    """
    record: dict[str, Any] = {}
    for metric in PRIMARY_METRICS:
        test = primary_metric(metric, y_test, pred_test)
        train = primary_metric(metric, y_train, pred_train)
        record[f"{RERUN_PREFIX}test_{metric}"] = test
        record[f"{RERUN_PREFIX}train_{metric}"] = train
        record[f"{RERUN_PREFIX}generalization_gap_{metric}"] = train - test
    labels = np.arange(n_classes)
    record[RERUN_MATRIX_KEYS[0]] = confusion_matrix(y_test, pred_test, labels=labels).tolist()
    record[RERUN_MATRIX_KEYS[1]] = confusion_matrix(y_train, pred_train, labels=labels).tolist()
    return record


def extend_record(record: dict[str, Any], reruns: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-seed reruns into a stored record and add their mean and std.

    Parameters
    ----------
    record : dict
        Stored pipeline record with a ``"per_seed"`` list. Left unchanged.
    reruns : list of dict
        Output of ``seed_record`` per seed, in the order of ``record["per_seed"]``.

    Returns
    -------
    extended : dict
        Copy of ``record`` with merged ``"per_seed"`` entries and ``_mean`` and ``_std`` (ddof=0) per rerun
        key.
    """
    extended = dict(record)
    extended["per_seed"] = [{**stored, **rerun} for stored, rerun in zip(record["per_seed"], reruns, strict=True)]
    for key in RERUN_SEED_KEYS:
        values = np.array([rerun[key] for rerun in reruns], dtype=float)
        extended[f"{key}_mean"] = float(values.mean())
        extended[f"{key}_std"] = float(values.std(ddof=0))
    return extended


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Serialize a payload to JSON and replace the file atomically."""
    write_text_atomic(path, json.dumps(serialize(payload), indent=2))


def write_predictions_atomic(path: Path, seeds: list[int], pred_train: np.ndarray, pred_test: np.ndarray) -> None:
    """Write per-seed predictions atomically as a compressed archive.

    Parameters
    ----------
    path : Path
        Target ``.npz`` file.
    seeds : list of int
        Seed per prediction row.
    pred_train : ndarray of shape (n_seeds, n_train)
        Train label codes, stored as int8.
    pred_test : ndarray of shape (n_seeds, n_test)
        Test label codes, stored as int8.
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                seeds=np.array(seeds),
                pred_train=pred_train.astype(np.int8),
                pred_test=pred_test.astype(np.int8),
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def environment() -> dict[str, Any]:
    """Return the Python version, package versions and BLAS thread pools."""
    from threadpoolctl import threadpool_info

    return {
        "python": platform.python_version(),
        "packages": package_versions(MANIFEST_PACKAGES),
        "blas": [{key: pool[key] for key in BLAS_KEYS} for pool in threadpool_info()],
    }


class Manifest:
    """Run manifest kept in memory and written on ``save``.

    Parameters
    ----------
    path : Path
        Manifest file. Loaded if it exists.

    Attributes
    ----------
    data : dict
        Manifest content with a ``"runs"`` list and a ``"pipelines"`` dict keyed by pipeline id.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = read_json(path) if path.exists() else {"runs": [], "pipelines": {}}

    def save(self) -> None:
        """Write the manifest atomically."""
        write_json_atomic(self.path, self.data)


def prepare_pipeline(
    pipeline_id: str, inputs: dict[str, Any], spill_dir: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], Path]:
    """Transform the inputs for one pipeline and spill the test tensor to disk.

    Parameters
    ----------
    pipeline_id : str
        One of ``PIPELINE_IDS``.
    inputs : dict
        Output of ``load_inputs``.
    spill_dir : Path
        Directory for the spill file.

    Returns
    -------
    X_train_t : ndarray
        Transformed train series.
    X_test_t : memmap
        Transformed test series.
    aux : dict
        Pipeline diagnostics, see ``transform_train_test``.
    pipeline_spill : Path
        Spill file of ``X_test_t``. Absent if the transform already returned a memmap. The caller deletes it.
    """
    X_train_t, X_test_t, aux = transform_train_test(
        pipeline_id, inputs["X_train"], inputs["X_test"], inputs["point_train"], inputs["point_test"]
    )
    pipeline_spill = spill_dir / f"{pipeline_id}_X_test.npy"
    if not isinstance(X_test_t, np.memmap):
        X_test_t = spill(X_test_t, spill_dir, pipeline_spill.name)
        gc.collect()
        malloc_trim()
    log_rss(f"{pipeline_id} after preprocessing")
    return X_train_t, X_test_t, aux, pipeline_spill


def pipeline_done(pipeline_dir: Path) -> bool:
    """Return True if predictions and the rerun metrics of every seed are stored."""
    if not (pipeline_dir / PREDICTIONS_FILE).exists() or not (pipeline_dir / METRICS_FILE).exists():
        return False
    return all(RERUN_SEED_KEYS[0] in entry for entry in read_json(pipeline_dir / METRICS_FILE)["per_seed"])


def sync_summary(run_dir: Path) -> None:
    """Replace summary records of finished pipelines with their metrics files."""
    summary = read_json(run_dir / SUMMARY_FILE)
    results = [
        read_json(run_dir / r["pipeline"] / METRICS_FILE) if pipeline_done(run_dir / r["pipeline"]) else r
        for r in summary["results"]
    ]
    if results != summary["results"]:
        write_extension(run_dir / SUMMARY_FILE, {**summary, "results": results})


def write_factorial_effects(run_dir: Path) -> None:
    """Write one factorial-effects file per primary rerun metric."""
    records = [read_json(run_dir / pipeline_id / METRICS_FILE) for pipeline_id in PIPELINE_IDS]
    for metric, filename in EFFECT_FILES.items():
        pipeline_stats = [
            {"pipeline": r["pipeline"], metric: r[f"{metric}_mean"], f"{metric}_std": r[f"{metric}_std"]}
            for r in records
        ]
        write_json_atomic(run_dir / filename, compute_factorial_effects(pipeline_stats, metric=metric))
    logger.info("Wrote factorial effects for %s", list(EFFECT_FILES))


def heal_interrupted_pipelines(run_dir: Path, manifest: Manifest) -> None:
    """Mark pipelines left running by a killed run as done or interrupted."""
    for pipeline_id, entry in manifest.data["pipelines"].items():
        if entry.get("status") != "running":
            continue
        status = "done" if pipeline_done(run_dir / pipeline_id) else "interrupted"
        entry.update(status=status, status_set_on_restart_at=now_iso())
        logger.warning("Manifest entry of %s was left 'running' by a killed run; now %r", pipeline_id, status)
    manifest.save()
