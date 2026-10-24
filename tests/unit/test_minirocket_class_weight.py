from __future__ import annotations

import numpy as np

from models.minirocket.estimator import MiniRocketEstimator


def make_xy(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (20, 3, 60)).astype(np.float32)
    y = np.array([0] * 15 + [1] * 5)
    return x, y


def test_default_class_weight_is_balanced():
    x, y = make_xy()
    estimator = MiniRocketEstimator(n_kernels=200, random_state=0).fit(x, y)
    assert estimator.classifier_.class_weight == "balanced"


def test_class_weight_none_is_threaded():
    x, y = make_xy()
    estimator = MiniRocketEstimator(n_kernels=200, random_state=0, class_weight=None).fit(x, y)
    assert estimator.classifier_.class_weight is None
