"""Prior-shift correction of predicted class probabilities."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray


def prior_shift(proba: NDArray[Any], train_priors: NDArray[Any]) -> NDArray[Any]:
    """Divide probabilities by class priors and renormalize each row.

    If ``train_priors`` are the priors behind ``proba``, the result is the
    posterior under uniform class priors.

    Parameters
    ----------
    proba : ndarray of shape (n_samples, n_classes)
        Predicted probabilities.
    train_priors : ndarray of shape (n_classes,)
        Strictly positive class priors.

    Returns
    -------
    ndarray of shape (n_samples, n_classes)
        Rows sum to 1.

    References
    ----------
    Saerens, Latinne and Decaestecker, "Adjusting the outputs of a classifier to
    new a priori probabilities: a simple procedure", Neural Computation, 2002.
    """
    proba = np.asarray(proba, dtype=float)
    train_priors = np.asarray(train_priors, dtype=float)
    if proba.ndim != 2:
        raise ValueError(f"proba must be 2-D (n_samples, n_classes), got shape {proba.shape}")
    if train_priors.shape != (proba.shape[1],):
        raise ValueError(f"train_priors must have length n_classes={proba.shape[1]}, got shape {train_priors.shape}")
    adjusted = proba / train_priors
    return cast("NDArray[Any]", adjusted / adjusted.sum(axis=1, keepdims=True))


def p2p_priors(proba: NDArray[Any]) -> NDArray[Any]:
    """Return the mean predicted probability per class, normalized to sum to 1.

    ``proba`` has shape (n_samples, n_classes). The result has shape (n_classes,).
    """
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2:
        raise ValueError(f"proba must be 2-D (n_samples, n_classes), got shape {proba.shape}")
    effective = proba.mean(axis=0)
    return cast("NDArray[Any]", effective / effective.sum())


__all__ = ["p2p_priors", "prior_shift"]
