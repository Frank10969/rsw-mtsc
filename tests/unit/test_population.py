from __future__ import annotations

import pandas as pd
import pytest

from lib.constants import SAMPLE_ID_COLUMN
from lib.splits.population import (
    load_population,
    verify_population,
)


def test_guard_rejects_a_cache_without_sample_id_column():
    with pytest.raises(RuntimeError) as excinfo:
        verify_population(pd.DataFrame(index=range(3)), "cache old.parquet")

    assert SAMPLE_ID_COLUMN in str(excinfo.value)
    assert "--refresh-cache" not in str(excinfo.value)
    assert "refresh=True" in str(excinfo.value)


def test_a_stale_cache_is_rejected_rather_than_returned(tmp_path):
    stale = tmp_path / "population_meta.parquet"
    pd.DataFrame({"point": ["p"] * 10}).to_parquet(stale, index=False)

    with pytest.raises(RuntimeError, match=r"cache population_meta\.parquet"):
        load_population(path=stale)


def test_load_factory_metadata_reduces_signals_to_surrogates_and_keeps_column_order(tmp_path):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from lib.splits.population import NAN_SURROGATE, OK_SURROGATE, load_factory_metadata

    table = pa.table(
        {
            "point": ["P1", "P2", "P3", "P4"],
            "resistance": [[1.0, 2.0], [float("nan"), 1.0], None, [0.5]],
            "tip_wear": [0.1, 0.2, 0.3, 0.4],
            "displacement": [[1.0], [2.0], [3.0], [float("nan")]],
            "force": [[1.0], [1.0], None, [1.0]],
        }
    )
    path = tmp_path / "factory.parquet"
    pq.write_table(table, path, row_group_size=3)

    frame = load_factory_metadata(str(path))

    assert list(frame.columns) == ["point", "resistance", "tip_wear", "displacement", "force"]
    assert list(frame["point"]) == ["P1", "P2", "P3", "P4"]
    assert np.allclose(frame["tip_wear"], [0.1, 0.2, 0.3, 0.4])
    assert list(frame["resistance"]) == [OK_SURROGATE, NAN_SURROGATE, None, OK_SURROGATE]
    assert list(frame["displacement"]) == [OK_SURROGATE, OK_SURROGATE, OK_SURROGATE, NAN_SURROGATE]
    assert list(frame["force"]) == [OK_SURROGATE, OK_SURROGATE, None, OK_SURROGATE]
