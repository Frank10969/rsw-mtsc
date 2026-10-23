from __future__ import annotations

import numpy as np
import pytest

from models.quant.estimator import QuantEstimator
from models.quant.pasting import QUANT_N_ESTIMATORS, PastingQuantClassifier, stratified_row_batches

SEED = 42


TIMESTEPS = 96


CHANNELS = 3


INTERVAL_DEPTH = 2


QUANTILE_DIVISOR = 4


def make_xy(class_counts: dict[int, int], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    parts = [np.full(n, label, dtype=np.int64) for label, n in class_counts.items()]
    y = np.concatenate(parts)
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (len(y), CHANNELS, TIMESTEPS)).astype(np.float32)
    for label in class_counts:
        x[y == label] += float(label)
    order = rng.permutation(len(y))
    return x[order], y[order]


BALANCED_COUNTS = {0: 30, 1: 24, 2: 18, 3: 12}


@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_one_batch_identical_to_single_shot_head(class_weight):
    x, y = make_xy(BALANCED_COUNTS, seed=1)
    shared = {
        "interval_depth": INTERVAL_DEPTH,
        "quantile_divisor": QUANTILE_DIVISOR,
        "random_state": SEED,
        "use_gpu": False,
    }
    today = QuantEstimator(class_weight=class_weight, pasting_batch_rows=None, **shared).fit(x, y)
    pasting = QuantEstimator(class_weight=class_weight, pasting_batch_rows=len(y), **shared).fit(x, y)

    np.testing.assert_array_equal(today.predict(x), pasting.predict(x))
    np.testing.assert_allclose(today.predict_proba(x), pasting.predict_proba(x), rtol=0, atol=1e-9)


def test_stratified_batches_carry_every_class():
    _, y = make_xy({0: 40, 1: 25, 2: 15, 3: 3}, seed=2)
    batches = stratified_row_batches(y, batch_rows=20, random_state=SEED)

    assert len(batches) == 3
    assert sum(len(b) for b in batches) == len(y)
    all_classes = set(np.unique(y).tolist())
    for batch in batches:
        assert set(y[batch].tolist()) == all_classes


def test_tree_budget_exact_when_not_divisible():
    x, y = make_xy({0: 40, 1: 25, 2: 15, 3: 10}, seed=3)
    clf = PastingQuantClassifier(
        interval_depth=INTERVAL_DEPTH,
        quantile_divisor=QUANTILE_DIVISOR,
        random_state=SEED,
        class_weight="balanced",
        use_gpu=False,
        batch_rows=30,
    ).fit(x, y)

    assert len(stratified_row_batches(y, 30, SEED)) == 3
    assert QUANT_N_ESTIMATORS % 3 != 0
    assert len(clf.estimator_.estimators_) == QUANT_N_ESTIMATORS
    assert clf.estimator_.n_estimators == QUANT_N_ESTIMATORS


def test_chunk_predict_matches_full_matrix_predict():
    x, y = make_xy(BALANCED_COUNTS, seed=4)
    clf = PastingQuantClassifier(
        interval_depth=INTERVAL_DEPTH,
        quantile_divisor=QUANTILE_DIVISOR,
        random_state=SEED,
        class_weight=None,
        use_gpu=False,
        batch_rows=25,
    ).fit(x, y)

    proba_chunked = clf.predict_proba(x)
    proba_full = clf.estimator_.predict_proba(clf.transformer_.transform(x))

    np.testing.assert_allclose(proba_chunked, proba_full, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(clf.predict(x), clf.classes_[np.argmax(proba_full, axis=1)])


def test_pasting_estimator_conformance():
    x, y = make_xy(BALANCED_COUNTS, seed=5)
    m = QuantEstimator(
        interval_depth=INTERVAL_DEPTH,
        quantile_divisor=QUANTILE_DIVISOR,
        random_state=SEED,
        use_gpu=False,
        class_weight="balanced",
        pasting_batch_rows=25,
    ).fit(x, y)

    proba = m.predict_proba(x)
    assert proba.shape == (len(x), m.n_classes_)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    preds = m.predict(x)
    assert preds.shape == (len(x),)
    assert set(preds.tolist()).issubset(set(m.classes_.tolist()))
