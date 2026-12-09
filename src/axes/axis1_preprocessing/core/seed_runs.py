"""Per-seed execution helpers and factorial effects for axis 1 pipelines."""

from __future__ import annotations

import gc
import json
import os
import platform
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
from axes.axis1_preprocessing.core.population_bundle import spill_root
from axes.system_info import package_versions
from lib.io import close_memmap, read_json, serialize, write_text_atomic
from lib.logging_setup import get_logger
from lib.proba import chunked
from lib.runlog import log_rss, malloc_trim
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE

logger = get_logger(__name__)

METRICS_FILE = "metrics.json"
SUMMARY_FILE = "summary.json"
PREDICTIONS_FILE = "seed_predictions.npz"

PRIMARY_METRICS = ("f1_macro", "balanced_accuracy", "mcc")
SEED_METRIC_KEYS = tuple(
    f"{side}_{metric}" for metric in PRIMARY_METRICS for side in ("test", "train", "generalization_gap")
)
MATRIX_KEYS = ("test_confusion_matrix", "train_confusion_matrix")

EFFECT_FILES = {f"test_{metric}": f"factorial_effects_{metric}.json" for metric in PRIMARY_METRICS}

MANIFEST_PACKAGES = ("numpy", "scikit-learn", "aeon", "scipy", "threadpoolctl", "numba")
BLAS_KEYS = ("internal_api", "version")

PREDICT_CHUNK_ROWS = 50_000

EstimatorFactory = Callable[[int], Any]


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


@contextmanager
def open_inputs(run_dir: Path, spill_prefix: str) -> Iterator[tuple[dict[str, Any], Path]]:
    """Yield the inputs of a run and a temporary directory for spilled arrays.

    On exit the test memmap is closed before the directory is removed.

    Parameters
    ----------
    run_dir : Path
        Run directory holding the train subsample.
    spill_prefix : str
        Name prefix of the temporary directory.

    Yields
    ------
    inputs : dict
        Result of ``load_inputs``.
    spill_dir : Path
        Temporary directory.
    """
    with tempfile.TemporaryDirectory(prefix=spill_prefix, dir=spill_root()) as spill_name:
        spill_dir = Path(spill_name)
        inputs = load_inputs(run_dir, spill_dir)
        try:
            yield inputs, spill_dir
        finally:
            close_memmap(inputs.pop("X_test", None))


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
    """Return the primary metrics and confusion matrices of one seed.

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
        Test, train and generalization gap (train minus test) per primary metric, plus test and train
        confusion matrices as nested lists.
    """
    record: dict[str, Any] = {}
    for metric in PRIMARY_METRICS:
        test = primary_metric(metric, y_test, pred_test)
        train = primary_metric(metric, y_train, pred_train)
        record[f"test_{metric}"] = test
        record[f"train_{metric}"] = train
        record[f"generalization_gap_{metric}"] = train - test
    labels = np.arange(n_classes)
    record[MATRIX_KEYS[0]] = confusion_matrix(y_test, pred_test, labels=labels).tolist()
    record[MATRIX_KEYS[1]] = confusion_matrix(y_train, pred_train, labels=labels).tolist()
    return record


def extend_record(record: dict[str, Any], seed_scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-seed scores into a record and add mean and std across seeds.

    Parameters
    ----------
    record : dict
        Pipeline record with a ``"per_seed"`` list. Left unchanged.
    seed_scores : list of dict
        Output of ``seed_record`` per seed, in the order of ``record["per_seed"]``.

    Returns
    -------
    extended : dict
        Copy of ``record`` with merged ``"per_seed"`` entries and mean, ``_mean`` and ``_std`` (ddof=0) per key in
        ``SEED_METRIC_KEYS``.
    """
    extended = dict(record)
    extended["per_seed"] = [
        {**stored, **scores} for stored, scores in zip(record["per_seed"], seed_scores, strict=True)
    ]
    for key in SEED_METRIC_KEYS:
        values = np.array([scores[key] for scores in seed_scores], dtype=float)
        mean = float(values.mean())
        extended[key] = mean
        extended[f"{key}_mean"] = mean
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
        data = read_json(path, default={"runs": [], "pipelines": {}})
        self.data: dict[str, Any] = data if data is not None else {"runs": [], "pipelines": {}}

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
    """Return True if predictions and complete metrics exist for every seed."""
    if not (pipeline_dir / PREDICTIONS_FILE).exists() or not (pipeline_dir / METRICS_FILE).exists():
        return False
    metrics = read_json(pipeline_dir / METRICS_FILE)
    if not isinstance(metrics, dict) or "per_seed" not in metrics:
        return False
    per_seed = metrics["per_seed"]
    required = (*SEED_METRIC_KEYS, *MATRIX_KEYS)
    return all(key in entry for entry in per_seed for key in required)


def write_factorial_effects(run_dir: Path) -> None:
    """Write one factorial-effects file per primary metric."""
    records = [read_json(run_dir / pipeline_id / METRICS_FILE) or {} for pipeline_id in PIPELINE_IDS]
    for metric, filename in EFFECT_FILES.items():
        write_json_atomic(run_dir / filename, compute_factorial_effects(records, metric=metric))
    logger.info("Wrote factorial effects for %s", list(EFFECT_FILES))
