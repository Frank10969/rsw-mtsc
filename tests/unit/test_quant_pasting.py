from __future__ import annotations

import numpy as np
import pytest

from models.quant.estimator import QuantEstimator
from models.quant.pasting import stratified_row_batches

SEED = 42
TIMESTEPS = 96
CHANNELS = 3
INTERVAL_DEPTH = 2
QUANTILE_DIVISOR = 4
CLASS_COUNTS = {0: 30, 1: 24, 2: 18, 3: 12}


def make_xy(class_counts: dict[int, int], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    parts = [np.full(n, label, dtype=np.int64) for label, n in class_counts.items()]
    y = np.concatenate(parts)
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (len(y), CHANNELS, TIMESTEPS)).astype(np.float32)
    for label in class_counts:
        x[y == label] += float(label)
    order = rng.permutation(len(y))
    return x[order], y[order]


@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_one_batch_identical_to_single_shot_head(class_weight):
    x, y = make_xy(CLASS_COUNTS, seed=1)
    shared = {
        "interval_depth": INTERVAL_DEPTH,
        "quantile_divisor": QUANTILE_DIVISOR,
        "random_state": SEED,
        "use_gpu": False,
    }
    single_shot = QuantEstimator(class_weight=class_weight, pasting_batch_rows=None, **shared).fit(x, y)
    pasting = QuantEstimator(class_weight=class_weight, pasting_batch_rows=len(y), **shared).fit(x, y)

    unseen, _ = make_xy(CLASS_COUNTS, seed=2)
    np.testing.assert_array_equal(single_shot.predict(unseen), pasting.predict(unseen))
    np.testing.assert_allclose(single_shot.predict_proba(unseen), pasting.predict_proba(unseen), rtol=0, atol=1e-9)


def test_stratified_batches_carry_every_class():
    _, y = make_xy({0: 40, 1: 25, 2: 15, 3: 3}, seed=2)
    batches = stratified_row_batches(y, batch_rows=20, random_state=SEED)

    assert len(batches) == 3
    assert sum(len(b) for b in batches) == len(y)
    all_classes = set(np.unique(y).tolist())
    for batch in batches:
        assert set(y[batch].tolist()) == all_classes


def test_pasting_keeps_the_trees_of_every_batch():
    x, y = make_xy({0: 31, 1: 25, 2: 19, 3: 12}, seed=3)
    batch_rows = 44
    batch_sizes = {len(batch) for batch in stratified_row_batches(y, batch_rows, SEED)}
    shared = {"interval_depth": INTERVAL_DEPTH, "quantile_divisor": QUANTILE_DIVISOR, "random_state": SEED}
    model = QuantEstimator(pasting_batch_rows=batch_rows, **shared).fit(x, y)

    root_sizes = {tree.tree_.n_node_samples[0] for tree in model.classifier_.estimator_.estimators_}

    assert root_sizes == batch_sizes == {44, 43}
