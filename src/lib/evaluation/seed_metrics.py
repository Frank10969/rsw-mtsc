"""Per-seed pipeline metrics and their aggregation over seeds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef

from lib.evaluation.metrics import calculate_metrics

SEED_AGG_KEYS = (
    "train_f1_macro",
    "test_f1_macro",
    "generalization_gap_f1_macro",
    "train_accuracy",
    "test_accuracy",
    "generalization_gap_accuracy",
    "test_f1_weighted",
    "test_mcc",
    "roc_auc_macro",
    "roc_auc_weighted",
    "roc_auc_ovo",
)


def pipeline_metrics(
    pipeline_id: str,
    y_train: NDArray[Any],
    y_pred_train: NDArray[Any],
    y_test: NDArray[Any],
    y_pred_test: NDArray[Any],
    y_proba_test: NDArray[Any],
    classes_raw: NDArray[Any],
) -> dict[str, Any]:
    """Return train and test scores of one fitted pipeline.

    Parameters
    ----------
    pipeline_id : str
        Identifier stored under ``pipeline``.
    y_train, y_pred_train : ndarray of shape (n_train,)
        True and predicted training labels.
    y_test, y_pred_test : ndarray of shape (n_test,)
        True and predicted test labels.
    y_proba_test : ndarray of shape (n_test, n_classes)
        Test class probabilities for ROC AUC.
    classes_raw : ndarray of shape (n_classes,)
        Class names. Labels are integer codes into this array.

    Returns
    -------
    dict
        The scores in ``SEED_AGG_KEYS``, each generalization gap being train minus
        test, plus the pipeline id, the test confusion matrix and the class names.
    """
    n_classes = len(classes_raw)
    train_f1 = float(f1_score(y_train, y_pred_train, average="macro", zero_division=0))
    test_f1 = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))
    train_acc = float(accuracy_score(y_train, y_pred_train))
    test_acc = float(accuracy_score(y_test, y_pred_test))
    roc = calculate_metrics(y_test, y_pred_test, y_proba_test)
    return {
        "pipeline": pipeline_id,
        "train_f1_macro": train_f1,
        "test_f1_macro": test_f1,
        "generalization_gap_f1_macro": train_f1 - test_f1,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "generalization_gap_accuracy": train_acc - test_acc,
        "test_f1_weighted": float(roc["f1_weighted"]),
        "test_mcc": float(matthews_corrcoef(y_test, y_pred_test)),
        "roc_auc_macro": float(roc["roc_auc_macro"]),
        "roc_auc_weighted": float(roc["roc_auc_weighted"]),
        "roc_auc_ovo": float(roc["roc_auc_ovo"]),
        "confusion_matrix": confusion_matrix(y_test, y_pred_test, labels=np.arange(n_classes)).tolist(),
        "class_names": [str(raw_class) for raw_class in classes_raw],
    }


def add_seed_mean_std(record: dict[str, Any], per_seed: list[dict[str, Any]], keys: Sequence[str]) -> None:
    """Set the mean over seeds and its ``_mean`` and ``_std`` companions in place.

    Parameters
    ----------
    record : dict
        Record that receives, per key, the mean under the key itself, again under
        ``<key>_mean`` and the population std (ddof=0) under ``<key>_std``.
    per_seed : list of dict
        One score dict per seed, each holding every key in ``keys``.
    keys : sequence of str
        Score keys to aggregate, in the order they are set.
    """
    for key in keys:
        values = np.array([scores[key] for scores in per_seed], dtype=float)
        mean = float(values.mean())
        record[key] = mean
        record[f"{key}_mean"] = mean
        record[f"{key}_std"] = float(values.std(ddof=0))


def aggregate_seed_metrics(per_seed: list[dict[str, Any]], seeds: tuple[int, ...]) -> dict[str, Any]:
    """Combine per-seed records into one record with mean and std.

    Non-metric fields come from the first record. Each key in ``SEED_AGG_KEYS``
    holds the mean over seeds and gets ``_mean`` and ``_std`` (population std)
    companions. ``per_seed`` keeps the individual values.

    Parameters
    ----------
    per_seed : list of dict
        Records from ``pipeline_metrics``, one per seed.
    seeds : tuple of int
        Seeds in the order of ``per_seed``.

    Returns
    -------
    dict
    """
    record = dict(per_seed[0])
    add_seed_mean_std(record, per_seed, SEED_AGG_KEYS)
    record["seeds"] = list(seeds)
    record["per_seed"] = [{key: float(m[key]) for key in SEED_AGG_KEYS} for m in per_seed]
    return record
