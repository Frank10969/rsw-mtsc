"""Majority and point lookup baselines for one training base."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from axes.axis3_heterogeneity.core.base_features import (
    FEATURE_SPACE_NONE,
    encode_labels,
    read_metadata_frame,
    to_global_proba,
)
from axes.axis3_heterogeneity.core.training_base_io import (
    BASELINE_CONTEXT_FILE,
    MAJORITY_ESTIMATOR,
    TrainingBase,
    base_identity,
    build_training_base_manifest,
    class_counts,
    confusion_metrics,
    predictions_frame,
    select_side_rows,
    training_base_id,
    write_training_base_artifacts,
)
from axes.system_info import peak_ram_mb
from lib.constants import SAMPLE_ID_COLUMN
from lib.logging_setup import get_logger
from lib.splits.axis3 import DEFECT_GROUP_COL, POINT_COLUMN, TEST_LABEL, TRAIN_LABEL
from models.point_majority.estimator import PointLookupBaseline

logger = get_logger(__name__)


def build_baseline(estimator: str, y_train: np.ndarray, train_points: np.ndarray) -> Any:
    """Fit the majority baseline or the per-point lookup baseline.

    Parameters
    ----------
    estimator : str
        ``MAJORITY_ESTIMATOR`` for the majority class. Any other value fits ``PointLookupBaseline``.
    y_train : ndarray of shape (n_train,)
        Integer class codes.
    train_points : ndarray of shape (n_train,)
        Weld point id per training row. Only the lookup baseline uses it.

    Returns
    -------
    object
        Fitted classifier with a ``classes_`` attribute.
    """
    if estimator == MAJORITY_ESTIMATOR:
        return DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
    return PointLookupBaseline().fit(y_train, train_points)


def baseline_proba(estimator: str, clf: Any, test_points: np.ndarray) -> np.ndarray:
    """Return (n_test, n_classes) test probabilities in global class order."""
    if estimator == MAJORITY_ESTIMATOR:
        return to_global_proba(clf.predict_proba(np.zeros((len(test_points), 1))), clf.classes_)
    return to_global_proba(clf.proba_for_points(test_points), clf.classes_)


def load_baseline_meta(
    base: TrainingBase,
    split: str,
    cut: str,
    n_rows: int | None,
    seed: int,
    restrict_ids: set[str] | None,
) -> pd.DataFrame:
    """Load sample id, defect group and point columns of one split side."""
    rows = select_side_rows(base, split, cut, n_rows, seed, restrict_ids)
    meta = read_metadata_frame(rows.path, rows.keep, [SAMPLE_ID_COLUMN, DEFECT_GROUP_COL, POINT_COLUMN])
    logger.info("%s %s: %d rows (%s)", training_base_id(base), split, len(meta), rows.path)
    return meta


def run_baseline_base(
    base: TrainingBase,
    cut: str,
    seed: int,
    out_dir: Path,
    n_train_rows: int | None,
    estimator: str,
    train_restrict_ids: set[str] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit a baseline on one training base, predict its test side, write outputs.

    Parameters
    ----------
    base : TrainingBase
        Training base to fit.
    cut : str
        Thickness cut, a key of ``CUTS``.
    seed : int
        Seed of the optional train subsample.
    out_dir : Path
        Output folder of this training base.
    n_train_rows : int or None
        Size of a random train subsample. None uses all train rows.
    estimator : str
        Baseline name, one of ``BASELINE_MODELS``.
    train_restrict_ids : set of str, default=None
        Use only these train sample ids, ignoring ``n_train_rows``. None applies no restriction.

    Returns
    -------
    metrics : dict
        Test metrics, timings and run configuration, as written to the metrics file.
    predictions : DataFrame
        Test predictions with true label, predicted label and one probability column per class.
    """
    # no features here, so load time fills the feature_seconds field
    load_start = time.perf_counter()
    train_meta = load_baseline_meta(base, TRAIN_LABEL, cut, n_train_rows, seed, train_restrict_ids)
    # test side stays complete, no subsample and no restriction
    test_meta = load_baseline_meta(base, TEST_LABEL, cut, None, seed, None)
    load_seconds = time.perf_counter() - load_start

    y_train = encode_labels(train_meta[DEFECT_GROUP_COL])
    y_test = encode_labels(test_meta[DEFECT_GROUP_COL])
    train_points = train_meta[POINT_COLUMN].to_numpy(dtype=str)
    test_points = test_meta[POINT_COLUMN].to_numpy(dtype=str)

    fit_start = time.perf_counter()
    clf = build_baseline(estimator, y_train, train_points)
    fit_seconds = time.perf_counter() - fit_start

    predict_start = time.perf_counter()
    proba = baseline_proba(estimator, clf, test_points)
    predict_seconds = time.perf_counter() - predict_start
    y_pred = proba.argmax(axis=1)

    config = {
        "cut": cut,
        "feature_space": FEATURE_SPACE_NONE,
        "estimator": estimator,
        "n_train_rows_requested": n_train_rows,
    }
    metrics: dict[str, Any] = {
        **base_identity(base),
        "estimator": estimator,
        "cut": cut,
        "feature_space": FEATURE_SPACE_NONE,
        "seed": int(seed),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "feature_seconds": load_seconds,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "train_class_counts": class_counts(y_train),
        **confusion_metrics(y_test, y_pred),
        "config": config,
        "peak_ram_mb": peak_ram_mb(),
    }
    predictions = predictions_frame(test_meta[SAMPLE_ID_COLUMN].to_numpy(), y_test, y_pred, proba)
    manifest = build_training_base_manifest(base, cut, FEATURE_SPACE_NONE, seed, None, config, estimator=estimator)
    write_training_base_artifacts(
        out_dir,
        predictions,
        manifest,
        metrics,
        context=(pd.DataFrame({POINT_COLUMN: train_points}), y_train),
        context_file=BASELINE_CONTEXT_FILE,
    )
    logger.info(
        "%s (%s) done: balanced_accuracy=%.4f f1_macro=%.4f mcc=%.4f n_train=%d n_test=%d",
        training_base_id(base),
        estimator,
        metrics["balanced_accuracy"],
        metrics["f1_macro"],
        metrics["mcc"],
        metrics["n_train"],
        metrics["n_test"],
    )
    return metrics, predictions
