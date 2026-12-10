from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lib.splits.axis2.val_creation import load_frozen_train
from lib.splits.split_bundle import SPLIT_TRAIN_FILE

N_CASES = 4
N_CHANNELS = 2
N_TIMEPOINTS = 5
POINTS = ["p10", "p2", "p2", "p300"]


@pytest.fixture
def arrays() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.normal(size=(N_CASES, N_CHANNELS, N_TIMEPOINTS)).astype(np.float32), np.array([2, 0, 1, 2])


@pytest.mark.parametrize("point_dtype", ["U4", "S4"])
def test_loader_returns_cases_labels_and_string_points(tmp_path: Path, arrays, point_dtype: str) -> None:
    X, y = arrays
    np.savez(
        tmp_path / SPLIT_TRAIN_FILE,
        X=X,
        y=y,
        point=np.array(POINTS, dtype=point_dtype),
        indices=np.arange(N_CASES),
    )

    X_loaded, y_loaded, point_loaded = load_frozen_train(tmp_path)

    np.testing.assert_array_equal(X_loaded, X)
    assert X_loaded.dtype == X.dtype
    np.testing.assert_array_equal(y_loaded, y)
    assert point_loaded.dtype.kind == "U"
    assert point_loaded.tolist() == POINTS


def test_loader_reads_only_the_three_members(tmp_path: Path, arrays) -> None:
    X, y = arrays
    np.savez(tmp_path / SPLIT_TRAIN_FILE, X=X, y=y, point=np.array(POINTS))

    loaded = load_frozen_train(tmp_path)

    assert len(loaded) == 3
