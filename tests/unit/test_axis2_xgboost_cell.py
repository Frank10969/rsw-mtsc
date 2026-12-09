from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.cell import MODEL_BUILDERS
from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.xgboost_cell import (
    XGBoostCellClassifier,
    XGBoostCellEstimator,
    xgboost_builder,
)
from lib.columns import CHANNEL_COLUMNS
from lib.feature_extraction import get_catch22_feature_names, save_feature_cache
from models.tabpfn.features import (
    catch22_test_cache_path,
    catch22_train_cache_path,
    category_levels,
    combine_features,
    to_tabpfn_numeric,
)

xgboost = pytest.importorskip("xgboost")

N_TRAIN = 24
N_TEST = 8
TRAIN_SIZE = 24
SEED = 5
N_FEATURES = 3 * 22


def features(n_rows: int, offset: int) -> np.ndarray:
    return np.random.default_rng(offset).normal(size=(n_rows, N_FEATURES))


@pytest.fixture
def cell_context(tmp_path: Path, empty_exclusions: None) -> CellContext:
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    names = get_catch22_feature_names(CHANNEL_COLUMNS)
    save_feature_cache(catch22_train_cache_path(data_dir, TRAIN_SIZE), features(N_TRAIN, 1), names)
    save_feature_cache(catch22_test_cache_path(data_dir), features(N_TEST, 2), names)
    pd.DataFrame({"point": [f"p{index % 5}" for index in range(N_TRAIN)]}).to_parquet(split_dir / "train_meta.parquet")
    pd.DataFrame({"point": [f"p{index % 5}" for index in range(N_TEST)]}).to_parquet(split_dir / "test_meta.parquet")
    return CellContext(TRAIN_SIZE, SEED, data_dir, split_dir, np.arange(N_TRAIN))


def train_labels() -> np.ndarray:
    return np.tile([0, 1, 2], N_TRAIN // 3)


@pytest.mark.parametrize("balanced", [False, True])
def test_builder_returns_a_tabpfn_feature_estimator_around_default_xgboost(
    cell_context: CellContext, balanced: bool
) -> None:
    estimator = xgboost_builder(balanced)(SEED, TRAIN_SIZE, cell_context)

    train_tensor = np.zeros((N_TRAIN, len(CHANNEL_COLUMNS), 4))
    y = train_labels()
    estimator.fit(train_tensor, y)

    names = get_catch22_feature_names(CHANNEL_COLUMNS)
    train_features = combine_features(
        features(N_TRAIN, 1), names, pd.DataFrame({"point": [f"p{i % 5}" for i in range(N_TRAIN)]})
    )
    reference = XGBoostCellClassifier(SEED, balanced).fit(
        to_tabpfn_numeric(train_features, category_levels(train_features)), y
    )
    assert isinstance(estimator, XGBoostCellEstimator)
    np.testing.assert_array_equal(
        estimator.predict_proba(train_tensor), reference.predict_proba(estimator.fit_features)
    )
    np.testing.assert_array_equal(
        estimator.predict(train_tensor), reference.classes_[np.argmax(estimator.predict_proba(train_tensor), axis=1)]
    )
    test_proba = estimator.predict_proba(np.zeros((N_TEST, len(CHANNEL_COLUMNS), 4)))
    assert test_proba.shape == (N_TEST, 3)
    np.testing.assert_allclose(test_proba.sum(axis=1), 1.0, atol=1e-5)


def test_model_table_offers_both_xgboost_lines(cell_context: CellContext) -> None:
    unweighted = MODEL_BUILDERS["xgboost_unweighted"](SEED, TRAIN_SIZE, cell_context)
    balanced = MODEL_BUILDERS["xgboost_balanced"](SEED, TRAIN_SIZE, cell_context)

    y = train_labels()
    tensor = np.zeros((N_TRAIN, len(CHANNEL_COLUMNS), 4))
    imbalanced_y = np.where(np.arange(N_TRAIN) < 20, 0, y)
    unweighted.fit(tensor, imbalanced_y)
    balanced.fit(tensor, imbalanced_y)

    assert not np.array_equal(unweighted.predict_proba(tensor), balanced.predict_proba(tensor))


def test_estimator_saves_the_fitted_inner_classifier(cell_context: CellContext, tmp_path: Path) -> None:
    estimator = xgboost_builder(False)(SEED, TRAIN_SIZE, cell_context)
    tensor = np.zeros((N_TRAIN, len(CHANNEL_COLUMNS), 4))
    estimator.fit(tensor, train_labels())

    name = estimator.persist_cell_model(tmp_path)

    loaded = joblib.load(tmp_path / name)
    assert name == "model.joblib"
    np.testing.assert_array_equal(loaded.classes_, [0, 1, 2])
    np.testing.assert_array_equal(loaded.predict_proba(estimator.fit_features), estimator.predict_proba(tensor))
