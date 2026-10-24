from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline

from lib.estimators import BaseTSCEstimator
from lib.preprocessing import P2MainGlobalZ

CLASS_COUNTS = {0: 80, 1: 30, 2: 8, 3: 2}


def make_xy(n_channels: int = 3, timesteps: int = 60, seed: int = 0):
    parts = [np.full(n, label, dtype=np.int64) for label, n in CLASS_COUNTS.items()]
    y = np.concatenate(parts)
    rng = np.random.default_rng(seed)
    rng.shuffle(y)
    X = rng.normal(0.0, 1.0, (len(y), n_channels, timesteps)).astype(np.float32)
    return X, y


class PriorDummy(BaseTSCEstimator):
    @property
    def supports_sample_weight(self) -> bool:
        return True

    def fit_model(self, X, y, sample_weight):
        weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        prior = np.array([weights[y == label].sum() for label in self.classes_], dtype=float)
        self.prior_ = prior / prior.sum()

    def predict_proba(self, X):
        return np.tile(self.prior_, (np.asarray(X).shape[0], 1))


class WeightlessDummy(BaseTSCEstimator):
    def fit_model(self, X, y, sample_weight):
        self.received_weight_ = sample_weight
        counts = np.array([(y == label).sum() for label in self.classes_], dtype=float)
        self.prior_ = counts / counts.sum()

    def predict_proba(self, X):
        return np.tile(self.prior_, (np.asarray(X).shape[0], 1))


def test_classes_and_predict_labels():
    X, y = make_xy()
    m = PriorDummy().fit(X, y)
    assert list(m.classes_) == [0, 1, 2, 3]
    assert m.n_classes_ == 4
    assert set(m.predict(X).tolist()).issubset(set(m.classes_.tolist()))


def test_predict_proba_shape_and_sums():
    X, y = make_xy()
    m = PriorDummy().fit(X, y)
    proba = m.predict_proba(X)
    assert proba.shape == (len(X), m.n_classes_)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_save_load_roundtrip(tmp_path):
    X, y = make_xy()
    m = PriorDummy().fit(X, y)
    path = tmp_path / "model.joblib"
    m.save(path)
    loaded = PriorDummy.load(path)
    assert np.array_equal(loaded.predict(X), m.predict(X))


def test_composes_in_pipeline():
    X, y = make_xy(timesteps=60)
    pipe = Pipeline([("p2", P2MainGlobalZ(n_trim_start=10, n_trim_end=15)), ("clf", PriorDummy())])
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == (len(X),)
    assert set(preds.tolist()).issubset({0, 1, 2, 3})


def test_sample_weight_used_when_supported():
    X, y = make_xy()
    weights = np.where(y == 3, 1000.0, 1.0)
    m_unweighted = PriorDummy().fit(X, y)
    m_weighted = PriorDummy().fit(X, y, sample_weight=weights)
    assert m_weighted.prior_[3] > m_unweighted.prior_[3]


def test_sample_weight_dropped_when_unsupported():
    X, y = make_xy()
    m = WeightlessDummy().fit(X, y, sample_weight=np.ones(len(y)))
    assert m.received_weight_ is None
