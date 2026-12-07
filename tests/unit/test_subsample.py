from __future__ import annotations

import numpy as np

from lib.splits.subsample import proportional_subsample

COUNTS = {0: 700, 1: 150, 2: 100, 3: 50}


Y = np.concatenate([np.full(n, label) for label, n in COUNTS.items()])


TRAIN_IDX = np.arange(len(Y))


def test_proportional_subsample_exact_size_and_priors():
    sub = proportional_subsample(TRAIN_IDX, Y, size=100, seed=42)
    assert len(sub) == 100
    classes, counts = np.unique(Y[sub], return_counts=True)
    assert dict(zip(classes.tolist(), counts.tolist())) == {0: 70, 1: 15, 2: 10, 3: 5}
