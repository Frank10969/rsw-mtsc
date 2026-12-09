from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import pytest

from models.quant.estimator import QuantEstimator
from models.quant.pasting import QUANT_N_ESTIMATORS, stratified_row_batches
from models.xgboost_meta.estimator import XGBoostMetaEstimator, resolve_xgb_params

xgb = pytest.importorskip("xgboost")

SEED = 42
CLASS_COUNTS = {0: 30, 1: 18, 2: 12}
XGB_PARAMS = {"n_estimators": 8, "max_depth": 3}


def numeric_xy() -> tuple[np.ndarray, np.ndarray]:
    y = np.concatenate([np.full(n, label, dtype=np.int64) for label, n in CLASS_COUNTS.items()])
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 1.0, (len(y), 4)) * np.array([1.0, 10.0, 0.1, 5.0]) + 3.0
    X[:, 0] += y
    order = rng.permutation(len(y))
    return X[order], y[order]


def categorical_frame(X: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    frame["kind"] = pd.Categorical(np.where(X[:, 0] > 3.5, "high", "low"), categories=["low", "high"])
    return frame


def reference_proba(X: Any, y: np.ndarray, scale: bool, categorical: bool) -> np.ndarray:
    from sklearn.preprocessing import StandardScaler

    params = resolve_xgb_params(XGB_PARAMS, len(np.unique(y)), SEED)
    if categorical:
        params["enable_categorical"] = True
        features = X
    elif scale:
        features = StandardScaler().fit(np.asarray(X, dtype=float)).transform(np.asarray(X, dtype=float))
    else:
        features = np.asarray(X, dtype=float)
    model = xgb.XGBClassifier(**params).fit(features, np.searchsorted(np.unique(y), y))
    return np.asarray(model.predict_proba(features))


@pytest.mark.parametrize("use_scaler", [True, False])
def test_xgboost_meta_matches_a_direct_booster_on_numeric_input(use_scaler: bool) -> None:
    X, y = numeric_xy()

    model = XGBoostMetaEstimator(xgb_params=XGB_PARAMS, random_state=SEED, use_scaler=use_scaler).fit(X, y)

    np.testing.assert_array_equal(model.predict_proba(X), reference_proba(X, y, use_scaler, False))
    assert model.categorical_ is False
    assert (model.scaler_ is not None) == use_scaler


@pytest.mark.parametrize("use_scaler", [True, False])
def test_xgboost_meta_keeps_category_columns_native_and_ignores_the_scaler(use_scaler: bool) -> None:
    X, y = numeric_xy()
    frame = categorical_frame(X)

    model = XGBoostMetaEstimator(xgb_params=XGB_PARAMS, random_state=SEED, use_scaler=use_scaler).fit(frame, y)

    np.testing.assert_array_equal(model.predict_proba(frame), reference_proba(frame, y, use_scaler, True))
    assert model.categorical_ is True
    assert model.scaler_ is None


def test_xgboost_meta_scales_numeric_frames_before_predicting() -> None:
    X, y = numeric_xy()
    frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])

    model = XGBoostMetaEstimator(xgb_params=XGB_PARAMS, random_state=SEED).fit(frame, y)

    np.testing.assert_array_equal(model.predict_proba(frame), reference_proba(X, y, True, False))
    np.testing.assert_array_equal(model.predict_proba(X), model.predict_proba(frame))


def quant_xy() -> tuple[np.ndarray, np.ndarray]:
    counts = {0: 31, 1: 25, 2: 19, 3: 12}
    y = np.concatenate([np.full(n, label, dtype=np.int64) for label, n in counts.items()])
    rng = np.random.default_rng(3)
    X = rng.normal(0.0, 1.0, (len(y), 3, 96)).astype(np.float32)
    for label in counts:
        X[y == label] += float(label)
    order = rng.permutation(len(y))
    return X[order], y[order]


def test_quant_pasting_splits_the_trees_evenly_and_gives_the_rest_to_the_last_batch() -> None:
    X, y = quant_xy()
    batch_rows = 44
    batches = stratified_row_batches(y, batch_rows, SEED)
    model = QuantEstimator(interval_depth=2, quantile_divisor=4, random_state=SEED, pasting_batch_rows=batch_rows).fit(
        X, y
    )

    trees = model.classifier_.estimator_.estimators_
    per_batch = max(1, QUANT_N_ESTIMATORS // len(batches))
    per_size = Counter(int(tree.tree_.n_node_samples[0]) for tree in trees)

    assert len(trees) == QUANT_N_ESTIMATORS
    assert len(batches) == 2
    assert per_size == {len(batches[0]): per_batch, len(batches[-1]): QUANT_N_ESTIMATORS - per_batch}


def test_quant_pasting_gives_every_tree_to_the_only_batch() -> None:
    X, y = quant_xy()

    model = QuantEstimator(interval_depth=2, quantile_divisor=4, random_state=SEED, pasting_batch_rows=len(y)).fit(
        X, y
    )

    trees = model.classifier_.estimator_.estimators_
    assert len(trees) == QUANT_N_ESTIMATORS
    assert {int(tree.tree_.n_node_samples[0]) for tree in trees} == {len(y)}
