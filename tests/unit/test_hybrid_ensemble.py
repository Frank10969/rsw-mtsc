from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from lib.estimators import BaseTSCEstimator
from models.hybrid_ensemble.estimator import HybridEnsembleEstimator
from models.hybrid_ensemble.voting import hard_vote, votes_to_proba

pytestmark = pytest.mark.usefixtures("empty_exclusions")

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


def test_hard_vote_three_way_tie_uses_tie_break_index():
    preds = np.array([[0], [1], [2]])
    assert hard_vote(preds, tie_break_index=2)[0] == 2
    assert hard_vote(preds, tie_break_index=1)[0] == 1
    assert hard_vote(preds, tie_break_index=0)[0] == 0


def test_votes_to_proba_sums_to_one():
    preds = np.array([[0, 1], [0, 1], [1, 2]])
    proba = votes_to_proba(preds, np.array([0, 1, 2]))
    assert proba.shape == (2, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.isclose(proba[0, 0], 2 / 3)
    assert np.isclose(proba[0, 1], 1 / 3)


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


def test_tie_break_falls_back_to_first_learner_when_quant_absent():
    X, y = make_xy()
    base_learners = [("a", ConstantStub(0)), ("b", ConstantStub(1)), ("c", ConstantStub(2))]
    ens = HybridEnsembleEstimator(base_learners=base_learners).fit(X, y)
    assert ens.tie_break_index_ == 0
    assert np.all(ens.predict(X) == 0)


def test_ensemble_majority_vote():
    X, y = make_xy()
    base_learners = [("a", ConstantStub(0)), ("b", ConstantStub(0)), ("c", ConstantStub(1))]
    ens = HybridEnsembleEstimator(base_learners=base_learners).fit(X, y)
    assert np.all(ens.predict(X) == 0)
    class0_col = int(np.where(ens.classes_ == 0)[0][0])
    assert np.allclose(ens.predict_proba(X)[:, class0_col], 2 / 3)


def test_ensemble_save_load(tmp_path):
    X, y = make_xy()
    base_learners = [("a", ConstantStub(0)), ("b", ConstantStub(1)), ("c", ConstantStub(2))]
    ens = HybridEnsembleEstimator(base_learners=base_learners).fit(X, y)
    path = tmp_path / "ens.joblib"
    ens.save(path)
    loaded = HybridEnsembleEstimator.load(path)
    assert np.array_equal(loaded.predict(X), ens.predict(X))


def make_metadata_frame(n_points: int = 200, n_rows: int = 400):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, n_rows)
    return pd.DataFrame(
        {
            "measurement": rng.normal(size=n_rows),
            "point": [f"p{i}" for i in rng.integers(0, n_points, n_rows)],
            "gun_type": rng.choice(["a", "b"], n_rows),
            "defect_group": y,
        }
    ), y


def test_named_native_category_column_stays_one_category_column():
    from lib.metadata_features import fit_metadata_features, transform_metadata_features

    df, _ = make_metadata_frame()
    wide, _ = fit_metadata_features(df, "defect_group", [], None)
    narrow, state = fit_metadata_features(df, "defect_group", [], None, native_category_columns=["point"])

    assert len([column for column in wide.columns if column.startswith("point")]) > 100
    assert list(narrow.columns).count("point") == 1
    assert str(narrow["point"].dtype) == "category"
    assert [column for column in narrow.columns if column.startswith("gun_type")]

    applied = transform_metadata_features(df, state)
    assert list(applied.columns) == list(narrow.columns)
    assert str(applied["point"].dtype) == "category"


def test_default_keeps_one_hot_encoding():
    import pandas as pd

    from lib.metadata_features import fit_metadata_features

    df, _ = make_metadata_frame()
    frame, state = fit_metadata_features(df, "defect_group", [], None)
    assert state["category_levels"] == {}
    assert frame.select_dtypes(include=["category"]).columns.empty
    assert isinstance(frame, pd.DataFrame)


def test_xgboost_meta_fits_natively_on_the_category_column():
    pytest.importorskip("xgboost")
    import numpy as np

    from models.hybrid_ensemble.routing import MetadataViewEstimator
    from models.xgboost_meta.estimator import XGBoostMetaEstimator

    df, y = make_metadata_frame()
    view = MetadataViewEstimator(
        XGBoostMetaEstimator(xgb_params={}, random_state=42),
        target_column="defect_group",
        channel_columns=[],
        native_category_columns=["point"],
    )
    view.fit(df, y)
    assert view.inner.categorical_ is True
    assert view.inner.scaler_ is None
    preds = view.predict(df)
    assert preds.shape == (len(y),)
    assert set(np.unique(preds)).issubset(set(np.unique(y)))


def test_xgboost_meta_without_native_categories_takes_the_ndarray_path():
    pytest.importorskip("xgboost")
    from models.hybrid_ensemble.routing import MetadataViewEstimator
    from models.xgboost_meta.estimator import XGBoostMetaEstimator

    df, y = make_metadata_frame(n_points=5)
    view = MetadataViewEstimator(
        XGBoostMetaEstimator(xgb_params={}, random_state=42), target_column="defect_group", channel_columns=[]
    )
    view.fit(df, y)
    assert view.inner.categorical_ is False
    assert view.inner.scaler_ is not None


class InputCaptureStub(BaseTSCEstimator):
    def __init__(self, constant: int = 0) -> None:
        self.constant = constant
        self.fit_inputs: list[object] = []

    def prepare_features(self, X):
        return X

    def fit_model(self, X, y, sample_weight):
        self.fit_inputs.append(X)

    def predict(self, X):
        return np.full(len(X), self.constant, dtype=np.int64)

    def predict_proba(self, X):
        proba = np.zeros((len(X), self.n_classes_))
        proba[:, 0] = 1.0
        return proba


def test_ensemble_preserves_dataframe_and_coerces_array_like_with_sample_weight_warning(caplog):
    df = pd.DataFrame({"feat": [1.0, 2.0, 3.0, 4.0], "cat": ["a", "b", "a", "b"]})
    y = np.array([0, 1, 0, 1])

    stub_df = InputCaptureStub(0)
    ens_df = HybridEnsembleEstimator(base_learners=[("stub", stub_df)])
    ens_df.fit(df, y)
    assert stub_df.fit_inputs[0] is df
    assert ens_df.is_fitted_ is True
    assert ens_df.n_classes_ == 2
    assert np.array_equal(ens_df.predict(df), np.zeros(len(df), dtype=np.int64))

    stub_arr = InputCaptureStub(1)
    ens_arr = HybridEnsembleEstimator(base_learners=[("stub", stub_arr)])
    with caplog.at_level(logging.WARNING):
        ens_arr.fit([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], y, sample_weight=np.ones(4))
    assert isinstance(stub_arr.fit_inputs[0], np.ndarray)
    assert "ignores sample_weight" in caplog.text
