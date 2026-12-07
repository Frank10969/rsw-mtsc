from __future__ import annotations

import numpy as np

from lib.splits import make_frozen_split
from lib.splits.frozen import make_frozen_split_point_aware

RANDOM_STATE = 42


TEST_SIZE = 0.2


CLASS_COUNTS = {0: 900, 1: 60, 2: 30, 3: 10}

N_POINTS = 4
STRATUM_SIZE = 40
SINGLETON_POINT = "single"


def make_imbalanced_y() -> np.ndarray:
    parts = [np.full(n, label, dtype=np.int64) for label, n in CLASS_COUNTS.items()]
    y = np.concatenate(parts)
    np.random.default_rng(0).shuffle(y)
    return y


def make_points_and_classes() -> tuple[np.ndarray, np.ndarray]:
    y = np.repeat(np.tile([0, 1], N_POINTS), STRATUM_SIZE)
    point = np.repeat([f"P{i}" for i in range(N_POINTS) for _ in (0, 1)], STRATUM_SIZE)
    order = np.random.default_rng(0).permutation(len(y))
    y, point = np.append(y[order], 2), np.append(point[order], SINGLETON_POINT)
    return y, point


def test_frozen_split_prior_matched():
    y = make_imbalanced_y()
    _, _, meta = make_frozen_split(y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    for label, p_global in meta["priors_global"].items():
        assert abs(meta["priors_test"][label] - p_global) <= 0.02
    assert meta["max_prior_deviation"] <= 0.02


def test_point_aware_split_is_seeded_complete_and_stratified_by_point_and_class():
    y, point = make_points_and_classes()

    train_idx, test_idx, _ = make_frozen_split_point_aware(y, point, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    again_train, again_test, _ = make_frozen_split_point_aware(
        y, point, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    np.testing.assert_array_equal(train_idx, again_train)
    np.testing.assert_array_equal(test_idx, again_test)
    assert np.array_equal(np.sort(np.concatenate([train_idx, test_idx])), np.arange(len(y)))
    in_test = np.isin(np.arange(len(y)), test_idx)
    for stratum_point in set(point) - {SINGLETON_POINT}:
        for label in (0, 1):
            stratum = (point == stratum_point) & (y == label)
            assert in_test[stratum].sum() == round(TEST_SIZE * STRATUM_SIZE)
    assert not in_test[point == SINGLETON_POINT].any()
