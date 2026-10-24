"""Class-proportional subsampling of the training split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.logging_setup import get_logger
from lib.splits.frozen import compute_priors

logger = get_logger(__name__)

SUBSAMPLE_FILE = "subsample.npz"


def save_subsample_npz(
    X: NDArray[Any],
    y: NDArray[Any],
    point: NDArray[Any],
    local_indices: NDArray[Any],
    path: Path,
) -> None:
    """Write a subsample and its positions in the source split to npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=X,
        y=y,
        point=point.astype("U"),
        local_indices=local_indices,
    )
    logger.info("Saved subsample npz to %s (n=%d)", path, len(y))


def proportional_subsample(train_idx: NDArray[Any], y: NDArray[Any], size: int, seed: int) -> NDArray[Any]:
    """Draw a class-proportional subsample of ``train_idx``.

    Class quotas follow the largest remainder method and are capped at the class
    counts.

    Parameters
    ----------
    train_idx : ndarray of int
        Candidate indices into ``y``.
    y : ndarray
        Labels, indexed by ``train_idx``.
    size : int
        Target size. ``size >= len(train_idx)`` returns ``train_idx`` unchanged.
    seed : int
        Seed of the random draw within each class.

    Returns
    -------
    ndarray
        Subset of ``train_idx`` in its original order.
    """
    if size >= len(train_idx):
        logger.warning("Requested train size %d >= available %d; using all train.", size, len(train_idx))
        return train_idx
    y_train = y[train_idx]
    classes, counts = np.unique(y_train, return_counts=True)
    raw = counts / counts.sum() * size
    alloc = np.floor(raw).astype(int)
    order = np.argsort(-(raw - alloc))
    alloc[order[: int(size - alloc.sum())]] += 1
    alloc = np.minimum(alloc, counts)
    rng = np.random.default_rng(seed)
    picked = [rng.permutation(np.where(y_train == cls)[0])[:n] for cls, n in zip(classes, alloc)]
    sub_local: NDArray[np.intp] = np.sort(np.concatenate(picked))
    return train_idx[sub_local]


def log_prior_match(y_full_train: NDArray[Any], y_sub: NDArray[Any]) -> None:
    """Log the class priors of the full training split next to the subsample's."""
    full = compute_priors(y_full_train)
    sub = compute_priors(y_sub)
    for cls in sorted(full):
        logger.info("  class %s: train_prior=%.4f sub_prior=%.4f", cls, full[cls], sub.get(cls, 0.0))
