from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.point_majority_cell import PointMajorityCellEstimator

SEED = 42
CHANNELS = 3
SERIES_LENGTH = 5


def zero_cases(n: int) -> np.ndarray:
    return np.zeros((n, CHANNELS, SERIES_LENGTH), dtype=np.float32)


def write_meta(split_dir, filename: str, points: list[str]) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"point": points, "defect_group": ["OK"] * len(points)}).to_parquet(split_dir / filename)


def make_context(tmp_path, train_points: list[str], test_points: list[str]) -> CellContext:
    split_dir = tmp_path / "split"
    write_meta(split_dir, "train_meta.parquet", train_points)
    write_meta(split_dir, "test_meta.parquet", test_points)
    return CellContext(
        train_size=len(train_points),
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=split_dir,
        local_indices=np.arange(len(train_points)),
    )


def test_point_lookup_uses_the_training_points_for_the_fitted_tensor(tmp_path):
    context = make_context(tmp_path, ["a", "b"], test_points=["b", "b", "b"])
    X_train = zero_cases(2)
    model = PointMajorityCellEstimator(context).fit(X_train, np.array([1, 3]))

    assert list(model.predict(X_train)) == [1, 3]
    assert list(model.predict(zero_cases(3))) == [3, 3, 3]


def test_point_lookup_rejects_a_tensor_that_matches_neither_side(tmp_path):
    context = make_context(tmp_path, ["a", "b"], test_points=["a", "b", "a"])
    model = PointMajorityCellEstimator(context).fit(zero_cases(2), np.array([0, 1]))

    with pytest.raises(ValueError, match="row mismatch: cases 99, test metadata 3"):
        model.predict(zero_cases(99))
