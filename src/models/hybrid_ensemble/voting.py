"""Hard voting and vote fractions over stacked label predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def hard_vote(predictions: NDArray[Any], tie_break_index: int) -> NDArray[Any]:
    """Return the most frequent label per sample.

    Parameters
    ----------
    predictions : ndarray of shape (n_learners, n_samples)
        Label predictions, one row per learner.
    tie_break_index : int
        Row whose label is taken when several labels share the highest count.

    Returns
    -------
    ndarray of shape (n_samples,)
        Voted labels.
    """
    predictions = np.asarray(predictions)
    n_cases = predictions.shape[1]
    out = np.empty(n_cases, dtype=predictions.dtype)
    for j in range(n_cases):
        column = predictions[:, j]
        labels, counts = np.unique(column, return_counts=True)
        max_count = counts.max()
        if (counts == max_count).sum() == 1:
            out[j] = labels[counts.argmax()]
        else:
            out[j] = column[tie_break_index]
    return out


def votes_to_proba(predictions: NDArray[Any], classes: NDArray[Any]) -> NDArray[Any]:
    """Return the fraction of learners voting for each class.

    Parameters
    ----------
    predictions : ndarray of shape (n_learners, n_samples)
        Label predictions, one row per learner.
    classes : ndarray of shape (n_classes,)
        Class labels that define the column order.

    Returns
    -------
    ndarray of shape (n_samples, n_classes)
        Vote fractions. Rows sum to one if every label is in ``classes``.
    """
    predictions = np.asarray(predictions)
    classes = np.asarray(classes)
    n_models, n_cases = predictions.shape
    proba = np.zeros((n_cases, len(classes)), dtype=float)
    for class_index, class_label in enumerate(classes):
        proba[:, class_index] = (predictions == class_label).sum(axis=0)
    return proba / n_models
