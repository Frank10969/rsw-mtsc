from __future__ import annotations

import numpy as np
import pytest

from axes.axis3_heterogeneity.core import base_features as feat
from lib.splits.axis3 import (
    FOUR_CLASSES,
)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))


def test_global_proba_places_a_missing_class_column() -> None:
    proba = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    placed = feat.to_global_proba(proba, np.array([0, 1, 3]))
    assert placed.shape == (2, len(FOUR_CLASSES))
    assert np.array_equal(placed[:, 2], np.zeros(2))
    assert np.array_equal(placed[:, [0, 1, 3]], proba)
