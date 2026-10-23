from __future__ import annotations

import numpy as np

from models.minirocket.estimator import MiniRocketEstimator
from models.quant.estimator import QuantEstimator

CLASS_COUNTS = {0: 30, 1: 18, 2: 12}


def make_xy(n_timepoints: int = 128, seed: int = 0):
    parts = [np.full(n, label, dtype=np.int64) for label, n in CLASS_COUNTS.items()]
    y = np.concatenate(parts)
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, (len(y), 3, n_timepoints)).astype(np.float32)
    for label in CLASS_COUNTS:
        X[y == label] += float(label)
    order = rng.permutation(len(y))
    return X[order], y[order]


def assert_conformance(model, X, y):
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), model.n_classes_)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    preds = model.predict(X)
    assert preds.shape == (len(X),)
    assert set(preds.tolist()).issubset(set(model.classes_.tolist()))


def test_minirocket_conformance_and_save_load(tmp_path):
    X, y = make_xy()
    m = MiniRocketEstimator(n_kernels=500, random_state=42, n_jobs=1)
    assert_conformance(m, X, y)
    path = tmp_path / "mr.joblib"
    m.save(path)
    loaded = MiniRocketEstimator.load(path)
    assert np.array_equal(loaded.predict(X), m.predict(X))


def test_minirocket_determinism():
    X, y = make_xy()
    a = MiniRocketEstimator(n_kernels=500, random_state=7, n_jobs=1).fit(X, y)
    b = MiniRocketEstimator(n_kernels=500, random_state=7, n_jobs=1).fit(X, y)
    assert np.array_equal(a.predict(X), b.predict(X))


def test_minirocket_proba_argmax_matches_predict():
    X, y = make_xy()
    m = MiniRocketEstimator(n_kernels=500, random_state=42, n_jobs=1).fit(X, y)
    proba = m.predict_proba(X)
    assert np.array_equal(m.classes_[np.argmax(proba, axis=1)], m.predict(X))


def test_minirocket_sample_weight_dropped_not_crash():
    X, y = make_xy()
    m = MiniRocketEstimator(n_kernels=500, random_state=42, n_jobs=1)
    m.fit(X, y, sample_weight=np.ones(len(y)))
    assert m.predict(X).shape == (len(X),)


def test_quant_conformance_and_save_load(tmp_path):
    X, y = make_xy(n_timepoints=128)
    m = QuantEstimator(interval_depth=2, quantile_divisor=4, random_state=42, n_jobs=1)
    assert_conformance(m, X, y)
    path = tmp_path / "q.joblib"
    m.save(path)
    loaded = QuantEstimator.load(path)
    assert np.array_equal(loaded.predict(X), m.predict(X))
