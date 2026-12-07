from __future__ import annotations

import numpy as np

from lib.data_loading import N_TIMEPOINTS
from models.minirocket.estimator import MiniRocketEstimator

CLASS_NAMES = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
N_CHANNELS = 3
N_POINTS = 6
FEW_KERNELS = 84


def small_estimator(seed: int) -> MiniRocketEstimator:
    return MiniRocketEstimator(n_kernels=FEW_KERNELS, random_state=seed, n_jobs=1)


def make_split(n_rows: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.arange(n_rows) % len(CLASS_NAMES)
    X = rng.standard_normal((n_rows, N_CHANNELS, N_TIMEPOINTS)).astype(np.float32)
    X += y[:, None, None].astype(np.float32)
    point = np.array([f"P{i % N_POINTS}" for i in range(n_rows)])
    return X, y.astype(np.int64), point
