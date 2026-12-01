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


@pytest.mark.parametrize(
    ("filters", "expected_timestamps"),
    [
        ([("flag", "==", False)], [3, 4]),
        ([("flag", "!=", False)], [1, 2]),
        ([("value", ">", 20)], [1, 3]),
        ([("value", "<", 30)], [2, 4]),
        ([("value", ">=", 20)], [1, 2, 3]),
        ([("value", "<=", 20)], [2, 4]),
        ([("missing_col", "==", 1)], [1, 2, 3, 4]),
        ([("value", "~=", 20)], [1, 2, 3, 4]),
    ],
    ids=["eq", "ne", "gt", "lt", "ge", "le", "absent_column", "unknown_op"],
)
def test_load_parquet_data_chunked_applies_operator_filters(
    sample_parquet: Path,
    filters: list[tuple[str, str, object]],
    expected_timestamps: list[int],
) -> None:
    loaded = load_parquet_data(
        str(sample_parquet),
        use_chunked=True,
        chunk_size=2,
        optimize_memory=False,
        filters=filters,
    )
    assert loaded["timestamp"].tolist() == expected_timestamps
