from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lib.splits.parquet_loader import load_parquet_data


@pytest.fixture
def sample_parquet(tmp_path: Path) -> Path:
    path = tmp_path / "sample.parquet"
    df = pd.DataFrame(
        {
            "value": [10, 20, 30, 40],
            "flag": [False, True, False, True],
            "timestamp": [4, 2, 3, 1],
        }
    )
    df.to_parquet(path, index=False)
    return path


def test_load_parquet_data_chunked_applies_the_equality_filter(sample_parquet: Path) -> None:
    loaded = load_parquet_data(
        str(sample_parquet),
        use_chunked=True,
        chunk_size=2,
        optimize_memory=False,
        filters=[("flag", "==", False)],
    )
    assert loaded["timestamp"].tolist() == [3, 4]
