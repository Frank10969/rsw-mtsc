from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.baseline_cell import PointLookupCellEstimator
from axes.axis2_architecture_scaling.core.cell_context import CellContext
from lib.splits.split_bundle import SPLIT_TEST_META_FILE, SPLIT_TRAIN_META_FILE

SEED = 42
CHANNELS = 3
SERIES_LENGTH = 5


def zero_cases(n: int) -> np.ndarray:
    return np.zeros((n, CHANNELS, SERIES_LENGTH), dtype=np.float32)


def make_context(tmp_path, train_points: list[str], test_points: list[str]) -> CellContext:
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    pd.DataFrame({"point": train_points}).to_parquet(split_dir / SPLIT_TRAIN_META_FILE)
    pd.DataFrame({"point": test_points}).to_parquet(split_dir / SPLIT_TEST_META_FILE)
    return CellContext(
        train_size=len(train_points),
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=split_dir,
        local_indices=np.arange(len(train_points)),
    )


def test_cell_estimator_scores_train_test_and_val_rows_by_their_own_points(tmp_path):
    context = make_context(tmp_path, ["a", "a", "b"], test_points=["b", "a"])
    X_train = zero_cases(3)
    model = PointLookupCellEstimator(context).fit(X_train, np.array([1, 1, 3]))

    assert model.classes_.tolist() == [1, 3]
    assert model.predict(X_train).tolist() == [1, 1, 3]
    assert model.predict(zero_cases(2)).tolist() == [3, 1]
    assert model.predict_proba_val(zero_cases(2), np.array([2, 0])).tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_cell_estimator_rejects_rows_that_match_no_metadata(tmp_path):
    context = make_context(tmp_path, ["a", "b"], test_points=["a", "b", "a"])
    model = PointLookupCellEstimator(context).fit(zero_cases(2), np.array([0, 1]))

    with pytest.raises(ValueError, match="row-align"):
        model.predict(zero_cases(99))
