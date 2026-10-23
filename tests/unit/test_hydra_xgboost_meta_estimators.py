from __future__ import annotations

import numpy as np
import pytest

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


def make_meta(n_features: int = 6, seed: int = 0):
    parts = [np.full(n, label, dtype=np.int64) for label, n in CLASS_COUNTS.items()]
    y = np.concatenate(parts)
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, (len(y), n_features)).astype(np.float64)
    X[:, 0] += y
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


def test_hydra_conformance_and_determinism():
    pytest.importorskip("aeon")
    from models.hydra.estimator import HydraEstimator

    X, y = make_xy()
    m = HydraEstimator(random_state=42, n_jobs=1)
    assert_conformance(m, X, y)

    a = HydraEstimator(random_state=7, n_jobs=1).fit(X, y)
    b = HydraEstimator(random_state=7, n_jobs=1).fit(X, y)
    assert np.array_equal(a.predict(X), b.predict(X))


def test_xgboost_meta_conformance_and_save_load(tmp_path):
    from models.xgboost_meta.estimator import XGBoostMetaEstimator

    X, y = make_meta()
    m = XGBoostMetaEstimator(xgb_params={}, random_state=42)
    assert_conformance(m, X, y)
    proba = m.predict_proba(X)
    assert np.array_equal(m.classes_[np.argmax(proba, axis=1)], m.predict(X))

    path = tmp_path / "xgbm.joblib"
    m.save(path)
    loaded = XGBoostMetaEstimator.load(path)
    assert np.array_equal(loaded.predict(X), m.predict(X))


def test_hydra_estimator_monster_head_is_deterministic_and_separates():
    pytest.importorskip("aeon")
    pytest.importorskip("torch")
    from models.hydra.estimator import HydraEstimator

    X, y = make_xy()
    first = HydraEstimator().fit(X, y).predict(X)
    second = HydraEstimator().fit(X, y).predict(X)
    assert np.array_equal(first, second)
    assert (first == y).mean() > 0.9


def test_hydra_monster_head_accepts_class_weight_and_it_changes_the_model():
    pytest.importorskip("aeon")
    pytest.importorskip("torch")
    from models.hydra.estimator import HydraEstimator

    X, y = make_xy()
    unweighted = HydraEstimator().fit(X, y).classifier_.head_
    weighted = HydraEstimator(class_weight="balanced").fit(X, y).classifier_.head_
    assert not np.allclose(unweighted.x_scaler_.mean_.cpu().numpy(), weighted.x_scaler_.mean_.cpu().numpy())


def test_hydra_feature_transform_matches_aeon_transform_plus_clamp_sqrt():
    pytest.importorskip("aeon")
    pytest.importorskip("torch")
    from models.hydra.gpu_hydra import HydraFeatureTransform, HydraTransformerGPU

    X, _ = make_xy()
    adapter = HydraFeatureTransform.fitted_on(X, None, None, random_state=42, n_jobs=1)
    reference = HydraTransformerGPU(random_state=42, n_jobs=1)
    reference.fit(X)
    expected = reference.transform(X).clamp(0).sqrt()
    assert adapter.num_features == expected.shape[1]
    assert np.allclose(adapter(X).numpy(), expected.numpy(), rtol=1e-5, atol=1e-5)
