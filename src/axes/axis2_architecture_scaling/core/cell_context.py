"""Per-cell context for estimators that read split metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CellContext:
    """Inputs a cell estimator needs beyond ``X`` and ``y``.

    Parameters
    ----------
    train_size : int
        Size of the training subsample.
    seed : int
        Random seed.
    data_dir : Path
        Subsample root.
    split_dir : Path
        Frozen split bundle directory.
    local_indices : ndarray of shape (n_train,)
        Row positions of the subsample in the split's training metadata.
    """

    train_size: int
    seed: int
    data_dir: Path
    split_dir: Path
    local_indices: np.ndarray
