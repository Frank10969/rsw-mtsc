"""Stratified frozen train/test splits with prior checks."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from lib.logging_setup import get_logger

logger = get_logger(__name__)

PRIOR_MATCH_TOLERANCE = 0.02
SPLIT_INDEX_DTYPE = np.int64


def compute_priors(y: NDArray[Any]) -> dict[int, float]:
    """Return the relative frequency of each label, keyed by int label."""
    classes, counts = np.unique(np.asarray(y), return_counts=True)
    total = int(counts.sum())
    return {int(label): float(n) / total for label, n in zip(classes, counts)}


def max_prior_deviation(priors_global: dict[int, float], priors_test: dict[int, float]) -> float:
    """Return the largest absolute prior difference over the global labels."""
    return max(abs(priors_test.get(label, 0.0) - p) for label, p in priors_global.items())


def make_frozen_split_point_aware(
    y: NDArray[Any],
    point: NDArray[Any],
    *,
    test_size: float,
    random_state: int,
) -> tuple[NDArray[Any], NDArray[Any], dict[str, Any]]:
    """Split stratified by the combination of weld point and class.

    Point-class strata with a single sample cannot be stratified and go to train.
    A warning is logged if a test prior deviates from the global prior by more
    than ``PRIOR_MATCH_TOLERANCE``.

    Parameters
    ----------
    y : ndarray of shape (n_samples,)
        Integer class labels.
    point : ndarray of shape (n_samples,)
        Weld point of each sample.
    test_size : float
        Test fraction of the stratifiable samples.
    random_state : int
        Seed of the split.

    Returns
    -------
    train_idx, test_idx : ndarray of int64
        Sorted positional indices.
    meta : dict
        Split settings, sizes, priors and point overlap counts.
    """
    y = np.asarray(y)
    point = np.asarray(point)
    # one stratum per weld point and class
    composite = np.array([f"{p}|{label}" for p, label in zip(point, y)])

    # train_test_split needs two samples per stratum
    # singletons stay in train
    unique_strata, counts = np.unique(composite, return_counts=True)
    multi_mask = np.isin(composite, unique_strata[counts >= 2])
    multi_idx = np.where(multi_mask)[0]
    singleton_idx = np.where(~multi_mask)[0]

    if multi_idx.size:
        train_multi, test_multi = train_test_split(
            multi_idx,
            test_size=test_size,
            random_state=random_state,
            stratify=composite[multi_idx],
        )
    else:
        # train_test_split rejects an empty index array
        train_multi = multi_idx
        test_multi = np.array([], dtype=SPLIT_INDEX_DTYPE)

    train_idx = np.sort(np.concatenate([train_multi, singleton_idx])).astype(SPLIT_INDEX_DTYPE)
    test_idx = np.sort(test_multi).astype(SPLIT_INDEX_DTYPE)

    priors_global = compute_priors(y)
    priors_test = compute_priors(y[test_idx])
    deviation = max_prior_deviation(priors_global, priors_test)
    if deviation > PRIOR_MATCH_TOLERANCE:
        logger.warning(
            "Point-class-stratified split prior deviation %.4f exceeds tolerance %.4f",
            deviation,
            PRIOR_MATCH_TOLERANCE,
        )

    n_unique_points = len(np.unique(point))
    test_pts = set(point[test_idx].tolist())
    train_pts = set(point[train_idx].tolist())
    n_train_only = len(train_pts - test_pts)
    n_orphan_test = len(test_pts - train_pts)
    n_in_both = len(train_pts & test_pts)
    if n_orphan_test:
        logger.warning("%d test points have no train welds (global fallback will be used)", n_orphan_test)
    logger.info(
        "Point-class split: %d unique points -- in both: %d, train only: %d, test only: %d",
        n_unique_points,
        n_in_both,
        n_train_only,
        n_orphan_test,
    )

    meta = {
        "split_type": "point_class_stratified",
        "seed": int(random_state),
        "test_size": float(test_size),
        "n_samples": len(y),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "max_prior_deviation": float(deviation),
        "n_unique_points": n_unique_points,
        "n_points_in_both": n_in_both,
        "n_train_only_points": n_train_only,
        "n_orphan_test_points": n_orphan_test,
        "priors_global": priors_global,
        "priors_train": compute_priors(y[train_idx]),
        "priors_test": priors_test,
    }
    return train_idx, test_idx, meta


def make_frozen_split(
    y: NDArray[Any],
    *,
    test_size: float,
    random_state: int,
) -> tuple[NDArray[Any], NDArray[Any], dict[str, Any]]:
    """Draw a class-stratified train/test split of positions.

    A warning is logged if a test prior deviates from the global prior by more
    than ``PRIOR_MATCH_TOLERANCE``.

    Parameters
    ----------
    y : ndarray of shape (n_samples,)
        Integer class labels.
    test_size : float
        Test fraction.
    random_state : int
        Seed of the split.

    Returns
    -------
    train_idx, test_idx : ndarray of int
        Positional indices.
    meta : dict
        Split settings, sample count and priors.
    """
    y = np.asarray(y)
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    priors_global = compute_priors(y)
    priors_test = compute_priors(y[test_idx])
    deviation = max_prior_deviation(priors_global, priors_test)
    if deviation > PRIOR_MATCH_TOLERANCE:
        logger.warning("Frozen-split prior deviation %.4f exceeds tolerance %.4f", deviation, PRIOR_MATCH_TOLERANCE)
    meta = {
        "seed": int(random_state),
        "test_size": float(test_size),
        "n_samples": len(y),
        "max_prior_deviation": deviation,
        "priors_global": priors_global,
        "priors_train": compute_priors(y[train_idx]),
        "priors_test": priors_test,
    }
    return train_idx, test_idx, meta
