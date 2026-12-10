"""Classification, calibration and confusion matrix metrics."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from lib.logging_setup import get_logger

logger = get_logger(__name__)

CALIBRATION_ECE_BINS_DEFAULT = 10


def safe_roc_auc(
    y_true: NDArray[Any],
    y_proba: NDArray[Any],
    multi_class: str,
    average: str,
) -> float:
    """Return ``roc_auc_score``, or NaN when sklearn cannot compute it."""
    try:
        return cast("float", roc_auc_score(y_true, y_proba, multi_class=multi_class, average=average))
    except (ValueError, TypeError) as exc:
        logger.warning("roc_auc (%s/%s) unavailable, reporting nan: %s", multi_class, average, exc)
        return np.nan


def calculate_metrics(
    y_test: NDArray[Any],
    y_pred: NDArray[Any],
    y_proba: NDArray[Any] | None = None,
) -> dict[str, float]:
    """Return accuracy, F1, precision, recall and ROC AUC scores.

    Parameters
    ----------
    y_test : ndarray of shape (n_samples,)
        True labels.
    y_pred : ndarray of shape (n_samples,)
        Predicted labels.
    y_proba : ndarray of shape (n_samples, n_classes), default=None
        Class probabilities. None sets the ROC AUC entries to NaN.

    Returns
    -------
    dict of str to float
        Accuracy, macro and weighted F1, precision and recall, and
        ``roc_auc_macro``, ``roc_auc_weighted`` (one-vs-rest) and ``roc_auc_ovo``.
    """
    metrics = {}

    metrics["accuracy"] = accuracy_score(y_test, y_pred)
    metrics["f1_macro"] = f1_score(y_test, y_pred, average="macro")
    metrics["f1_weighted"] = f1_score(y_test, y_pred, average="weighted")
    metrics["precision_macro"] = precision_score(y_test, y_pred, average="macro", zero_division=0)
    metrics["precision_weighted"] = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    metrics["recall_macro"] = recall_score(y_test, y_pred, average="macro", zero_division=0)
    metrics["recall_weighted"] = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    if y_proba is not None:
        metrics["roc_auc_macro"] = safe_roc_auc(y_test, y_proba, "ovr", "macro")
        metrics["roc_auc_weighted"] = safe_roc_auc(y_test, y_proba, "ovr", "weighted")
        metrics["roc_auc_ovo"] = safe_roc_auc(y_test, y_proba, "ovo", "macro")
    else:
        metrics["roc_auc_macro"] = np.nan
        metrics["roc_auc_weighted"] = np.nan
        metrics["roc_auc_ovo"] = np.nan

    return metrics


def checked_labels_and_proba(y_true: NDArray[Any], y_proba: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Return ``y_true`` and float ``y_proba`` after checking their shapes.

    Raises
    ------
    ValueError
        If ``y_proba`` is not 2-D or ``y_true`` does not hold one label per row.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_proba.ndim != 2:
        raise ValueError(f"y_proba must be 2-D (n_samples, n_classes), got shape {y_proba.shape}")
    if y_true.shape != (y_proba.shape[0],):
        raise ValueError(f"y_true must have length n_samples={y_proba.shape[0]}, got shape {y_true.shape}")
    return y_true, y_proba


def classwise_ece(y_true: NDArray[Any], y_proba: NDArray[Any], n_bins: int = CALIBRATION_ECE_BINS_DEFAULT) -> float:
    """Return the class-wise expected calibration error.

    Each class is scored one-vs-rest with ``n_bins`` equal-width confidence bins, and
    the result is the unweighted mean over classes.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        Integer labels in ``range(n_classes)``.
    y_proba : ndarray of shape (n_samples, n_classes)
        Predicted probabilities.
    n_bins : int, default=CALIBRATION_ECE_BINS_DEFAULT
        Number of bins on [0, 1].

    Returns
    -------
    float

    References
    ----------
    Kull et al., "Beyond temperature scaling: Obtaining well-calibrated multiclass
    probabilities with Dirichlet calibration", NeurIPS 2019.
    """
    y_true, y_proba = checked_labels_and_proba(y_true, y_proba)

    n_samples, n_classes = y_proba.shape
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_per_class = np.empty(n_classes)
    for class_index in range(n_classes):
        confidences = y_proba[:, class_index]
        outcomes = (y_true == class_index).astype(float)
        bin_ids = np.clip(np.digitize(confidences, bin_edges[1:-1], right=True), 0, n_bins - 1)
        ece = 0.0
        for bin_id in range(n_bins):
            in_bin = bin_ids == bin_id
            bin_count = int(in_bin.sum())
            if bin_count == 0:
                continue
            ece += (bin_count / n_samples) * abs(confidences[in_bin].mean() - outcomes[in_bin].mean())
        ece_per_class[class_index] = ece
    return float(ece_per_class.mean())


def class_averaged_brier(y_true: NDArray[Any], y_proba: NDArray[Any]) -> float:
    """Return the Brier score averaged over classes.

    The squared error to the one-hot target is averaged over samples per class,
    then over classes.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        Integer labels in ``range(n_classes)``.
    y_proba : ndarray of shape (n_samples, n_classes)
        Predicted probabilities.

    Returns
    -------
    float
    """
    y_true, y_proba = checked_labels_and_proba(y_true, y_proba)

    one_hot = np.zeros_like(y_proba)
    one_hot[np.arange(y_true.shape[0]), y_true.astype(np.intp)] = 1.0
    brier_per_class = ((y_proba - one_hot) ** 2).mean(axis=0)
    return float(brier_per_class.mean())


def metrics_from_confusion_matrix(
    cm: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return per-class F1, precision and recall from a confusion matrix.

    Parameters
    ----------
    cm : array-like of shape (n_classes, n_classes)
        Rows are true classes, columns predicted classes.

    Returns
    -------
    f1, precision, recall : ndarray of shape (n_classes,)
        Ratios with a zero denominator are 0.
    """
    matrix = np.asarray(cm, dtype=float)
    true_positive = np.diag(matrix)
    with np.errstate(invalid="ignore"):
        precision = np.nan_to_num(true_positive / matrix.sum(axis=0))
        recall = np.nan_to_num(true_positive / matrix.sum(axis=1))
        f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
    return f1, precision, recall


def aggregate_metrics_from_confusion_matrix(cm: ArrayLike) -> dict[str, float]:
    """Return aggregate scores computed from a confusion matrix.

    Parameters
    ----------
    cm : array-like of shape (n_classes, n_classes)
        Rows are true classes, columns predicted classes.

    Returns
    -------
    dict of str to float
        Accuracy, balanced accuracy and worst-class recall over classes with
        support, macro and weighted F1, macro precision, multiclass MCC and the
        number of predicted classes. Undefined scores are 0.
    """
    matrix = np.asarray(cm, dtype=float)
    f1, precision, recall = metrics_from_confusion_matrix(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    total = matrix.sum()
    present = support > 0

    # Multiclass MCC (Gorodkin, 2004).
    covariance = np.trace(matrix) * total - support @ predicted
    spread = np.sqrt((total**2 - predicted @ predicted) * (total**2 - support @ support))

    return {
        "accuracy": float(np.trace(matrix) / total) if total else 0.0,
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "f1_macro": float(f1.mean()),
        "f1_weighted": float((f1 * support).sum() / support.sum()) if support.sum() else 0.0,
        "precision_macro": float(precision.mean()),
        "mcc": float(covariance / spread) if spread else 0.0,
        "worst_class_recall": float(recall[present].min()) if present.any() else 0.0,
        "n_predicted_classes": float((predicted > 0).sum()),
    }


def metric_record(name: str, matrix: NDArray[Any], classes: list[str]) -> dict[str, Any]:
    """Return a JSON-ready record of aggregate and per-class metrics.

    Parameters
    ----------
    name : str
        Label stored under ``reference``.
    matrix : ndarray of shape (n_classes, n_classes)
        Confusion matrix, rows true and columns predicted.
    classes : list of str
        Class names in matrix order.

    Returns
    -------
    dict
        Keys ``reference``, ``n_test``, ``class_names``, ``metrics``,
        ``per_defect_group`` and ``confusion_matrix``.
    """
    f1, precision, recall = metrics_from_confusion_matrix(matrix)
    return {
        "reference": name,
        "n_test": int(matrix.sum()),
        "class_names": classes,
        "metrics": aggregate_metrics_from_confusion_matrix(matrix),
        "per_defect_group": {
            label: {
                "support": int(matrix[i].sum()),
                "recall": float(recall[i]),
                "precision": float(precision[i]),
                "f1": float(f1[i]),
            }
            for i, label in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
    }
