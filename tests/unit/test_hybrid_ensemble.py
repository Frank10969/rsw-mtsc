from __future__ import annotations

import numpy as np

from lib.estimators import BaseTSCEstimator
from models.hybrid_ensemble.estimator import HybridEnsembleEstimator
from models.hybrid_ensemble.voting import hard_vote

CLASS_COUNTS = {0: 20, 1: 12, 2: 8}


def make_xy(seed: int = 0):
    parts = [np.full(n, label, dtype=np.int64) for label, n in CLASS_COUNTS.items()]
    y = np.concatenate(parts)
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, (len(y), 3, 40)).astype(np.float32)
    order = rng.permutation(len(y))
    return X[order], y[order]


class ConstantStub(BaseTSCEstimator):
    def __init__(self, constant: int = 0):
        self.constant = constant

    def fit_model(self, X, y, sample_weight):
        pass

    def predict(self, X):
        return np.full(np.asarray(X).shape[0], self.constant, dtype=np.int64)

    def predict_proba(self, X):
        n = np.asarray(X).shape[0]
        proba = np.zeros((n, self.n_classes_))
        constant_index = int(np.where(self.classes_ == self.constant)[0][0]) if self.constant in self.classes_ else 0
        proba[:, constant_index] = 1.0
        return proba


def test_hard_vote_unanimous_and_majority():
    preds = np.array([[5, 5], [5, 7], [5, 7]])
    out = hard_vote(preds, tie_break_index=0)
    assert out[0] == 5
    assert out[1] == 7


def test_ensemble_three_way_tie_breaks_by_quant():
    X, y = make_xy()
    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(1)), ("xgboost_meta", ConstantStub(2))]
    ens = HybridEnsembleEstimator(base_learners=base_learners).fit(X, y)
    assert ens.tie_break_index_ == 1
    assert np.all(ens.predict(X) == 1)
    proba = ens.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.allclose(proba, 1 / 3)
