from __future__ import annotations

import numpy as np

from lib.splits import (
    make_frozen_split,
)

RANDOM_STATE = 42


TEST_SIZE = 0.2


CLASS_COUNTS = {0: 900, 1: 60, 2: 30, 3: 10}


def make_imbalanced_y() -> np.ndarray:
    parts = [np.full(n, label, dtype=np.int64) for label, n in CLASS_COUNTS.items()]
    y = np.concatenate(parts)
    np.random.default_rng(0).shuffle(y)
    return y


def test_frozen_split_is_deterministic():
    y = make_imbalanced_y()
    train_a, test_a, _ = make_frozen_split(y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_b, test_b, _ = make_frozen_split(y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    assert np.array_equal(train_a, train_b)
    assert np.array_equal(test_a, test_b)


def test_frozen_split_train_test_disjoint_and_complete():
    y = make_imbalanced_y()
    train_idx, test_idx, _ = make_frozen_split(y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))
    assert np.array_equal(np.sort(np.concatenate([train_idx, test_idx])), np.arange(len(y)))


def test_frozen_split_stratified_all_classes_present():
    y = make_imbalanced_y()
    train_idx, test_idx, _ = make_frozen_split(y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    for label in CLASS_COUNTS:
        assert label in y[train_idx]
        assert label in y[test_idx]


def test_frozen_split_prior_matched():
    y = make_imbalanced_y()
    _, _, meta = make_frozen_split(y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    for label, p_global in meta["priors_global"].items():
        assert abs(meta["priors_test"][label] - p_global) <= 0.02
    assert meta["max_prior_deviation"] <= 0.02
