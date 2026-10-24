from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib.splits.split_bundle import resolve_point_column
from lib.splits.subsample import proportional_subsample

COUNTS = {0: 700, 1: 150, 2: 100, 3: 50}


Y = np.concatenate([np.full(n, label) for label, n in COUNTS.items()])


TRAIN_IDX = np.arange(len(Y))


def test_proportional_subsample_exact_size_and_priors():
    sub = proportional_subsample(TRAIN_IDX, Y, size=100, seed=42)
    assert len(sub) == 100
    classes, counts = np.unique(Y[sub], return_counts=True)
    assert dict(zip(classes.tolist(), counts.tolist())) == {0: 70, 1: 15, 2: 10, 3: 5}


def test_proportional_subsample_is_nested_across_sizes():
    sub_small = proportional_subsample(TRAIN_IDX, Y, size=100, seed=42)
    sub_large = proportional_subsample(TRAIN_IDX, Y, size=300, seed=42)
    assert set(sub_small.tolist()).issubset(set(sub_large.tolist()))


def test_proportional_subsample_returns_all_when_size_exceeds_available():
    sub = proportional_subsample(TRAIN_IDX, Y, size=10_000, seed=42)
    assert np.array_equal(sub, TRAIN_IDX)


def test_resolve_point_column_finds_point_column():
    assert resolve_point_column(pd.DataFrame({"point": [1], "x": [2]})) == "point"
    with pytest.raises(ValueError):
        resolve_point_column(pd.DataFrame({"foo": [1]}))


def test_proportional_subsample_is_deterministic_for_fixed_seed():
    a = proportional_subsample(TRAIN_IDX, Y, size=100, seed=42)
    b = proportional_subsample(TRAIN_IDX, Y, size=100, seed=42)
    assert np.array_equal(a, b)
