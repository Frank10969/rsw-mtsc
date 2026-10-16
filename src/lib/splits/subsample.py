from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.logging_setup import get_logger
from lib.splits.frozen import compute_priors
from lib.splits.split_bundle import SplitBundle

logger = get_logger(__name__)

SUBSAMPLE_FILE = "subsample.npz"


def save_subsample_npz(
    X: NDArray[Any],
    y: NDArray[Any],
    point: NDArray[Any],
    local_indices: NDArray[Any],
    path: Path,
) -> None:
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
    full = compute_priors(y_full_train)
    sub = compute_priors(y_sub)
    for cls in sorted(full):
        logger.info("  class %s: train_prior=%.4f sub_prior=%.4f", cls, full[cls], sub.get(cls, 0.0))


def draw_and_save_subsample(bundle: SplitBundle, train_size: int, seed: int, subsample_dir: Path) -> NDArray[Any]:
    local_train_idx = np.arange(len(bundle.y_train))
    sub_local = proportional_subsample(local_train_idx, bundle.y_train, train_size, seed)
    logger.info(
        "Train subsample: %d of %d train welds (size target %d)", len(sub_local), len(bundle.y_train), train_size
    )
    log_prior_match(bundle.y_train, bundle.y_train[sub_local])

    subsample_path = subsample_dir / SUBSAMPLE_FILE
    if not subsample_path.exists():
        save_subsample_npz(
            bundle.X_train[sub_local],
            bundle.y_train[sub_local],
            bundle.point_train[sub_local],
            sub_local,
            subsample_path,
        )
    return sub_local
