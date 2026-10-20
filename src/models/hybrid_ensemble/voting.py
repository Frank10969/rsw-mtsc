from __future__ import annotations

import numpy as np


def hard_vote(predictions: np.ndarray, tie_break_index: int) -> np.ndarray:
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


def votes_to_proba(predictions: np.ndarray, classes: np.ndarray) -> np.ndarray:
    predictions = np.asarray(predictions)
    classes = np.asarray(classes)
    n_models, n_cases = predictions.shape
    proba = np.zeros((n_cases, len(classes)), dtype=float)
    for class_index, class_label in enumerate(classes):
        proba[:, class_index] = (predictions == class_label).sum(axis=0)
    return proba / n_models
