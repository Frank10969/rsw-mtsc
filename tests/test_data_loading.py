from __future__ import annotations

import numpy as np
import pandas as pd

from lib.data_loading import get_channel_columns


def test_detect_array_columns_finds_array_columns() -> None:
    from lib.data_loading import detect_array_columns

    df = pd.DataFrame(
        {
            "scalar_a": [1.0, 2.0, 3.0],
            "ALL_Current": [np.array([0.1, 0.2]), np.array([0.3]), np.array([0.4, 0.5])],
            "ALL_Voltage": [np.array([1.0]), np.array([2.0]), np.array([3.0])],
            "text": ["x", "y", "z"],
        }
    )

    array_cols = detect_array_columns(df)
    assert set(array_cols) == {"ALL_Current", "ALL_Voltage"}


def test_detect_array_columns_returns_empty_for_scalar_only_df() -> None:
    from lib.data_loading import detect_array_columns

    df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    assert detect_array_columns(df) == []


def test_detect_array_columns_handles_nan_values() -> None:
    from lib.data_loading import detect_array_columns

    df = pd.DataFrame(
        {
            "ALL_Current": [np.nan, np.array([1.0, 2.0]), np.nan],
            "ALL_Voltage": [np.nan, np.nan, np.nan],
        }
    )
    array_cols = detect_array_columns(df)
    assert "ALL_Current" in array_cols
    assert "ALL_Voltage" not in array_cols


def test_detect_array_columns_preserves_dataframe_column_order() -> None:
    from lib.data_loading import detect_array_columns

    df = pd.DataFrame(
        {
            "ALL_force": [np.array([0.1, 0.2])],
            "ALL_current": [np.array([0.3, 0.4])],
            "ALL_position": [np.array([0.5, 0.6])],
            "ALL_voltage": [np.array([0.7, 0.8])],
        }
    )
    assert detect_array_columns(df) == [
        "ALL_force",
        "ALL_current",
        "ALL_position",
        "ALL_voltage",
    ]

    df_reordered = df[["ALL_voltage", "ALL_force", "ALL_current", "ALL_position"]]
    assert detect_array_columns(df_reordered) == [
        "ALL_voltage",
        "ALL_force",
        "ALL_current",
        "ALL_position",
    ]


def make_channel_dataframe(n_samples: int = 6, seq_len: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "defect_class": ["a", "b", "a", "b", "a", "b"][:n_samples],
            "ALL_Current": [rng.normal(size=seq_len).astype(float) for _ in range(n_samples)],
            "ALL_Voltage": [rng.normal(size=seq_len).astype(float) for _ in range(n_samples)],
            "scalar_metric": rng.normal(size=n_samples),
            "category_col": ["A", "B", "A", "B", "A", "B"][:n_samples],
        }
    )
    return df


def test_get_channel_columns_detects_all_prefixed_arrays() -> None:
    df = make_channel_dataframe()
    channel_cols = get_channel_columns(df)
    assert set(channel_cols) == {"ALL_Current", "ALL_Voltage"}


def test_get_channel_columns_excludes_non_all_arrays() -> None:
    df = make_channel_dataframe()
    df["NON_PREFIX_Current"] = [np.zeros(10) for _ in range(len(df))]
    channel_cols = get_channel_columns(df)
    assert "NON_PREFIX_Current" not in channel_cols


def make_prefixed_demo_df() -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(42)
    n = 16
    ts_len = 64
    data = {
        "ALL_Current": [rng.standard_normal(ts_len).astype(np.float32) for _ in range(n)],
        "ALL_Voltage": [rng.standard_normal(ts_len).astype(np.float32) for _ in range(n)],
        "ALL_Position": [rng.standard_normal(ts_len).astype(np.float32) for _ in range(n)],
        "ALL_Force": [rng.standard_normal(ts_len).astype(np.float32) for _ in range(n)],
        "metadata_scalar": rng.standard_normal(n).astype(np.float32),
        "defect_class": ["nominal"] * n,
    }
    return pd.DataFrame(data)


def test_get_channel_columns_default_call_unchanged():
    from lib.data_loading import get_channel_columns

    df = make_prefixed_demo_df()
    cols = get_channel_columns(df)
    assert sorted(cols) == [
        "ALL_Current",
        "ALL_Force",
        "ALL_Position",
        "ALL_Voltage",
    ]


def test_get_channel_columns_schema_without_prefix():
    import numpy as np

    from lib.data_loading import get_channel_columns
    from lib.schema import DatasetSchema

    rng = np.random.default_rng(42)
    n, ts_len = 8, 100
    df = pd.DataFrame(
        {
            "resistance": [rng.standard_normal(ts_len).astype(np.float32) for _ in range(n)],
            "displacement": [rng.standard_normal(ts_len).astype(np.float32) for _ in range(n)],
            "force": [rng.standard_normal(ts_len).astype(np.float32) for _ in range(n)],
            "scalar_meta": rng.standard_normal(n).astype(np.float32),
        }
    )
    schema = DatasetSchema(
        name="3ch_main",
        channels=("resistance", "displacement", "force"),
        phases=(("MAIN", 125),),
        channel_prefix="",
        exclude_keywords=(),
    )
    cols = get_channel_columns(df, schema=schema)
    assert sorted(cols) == ["displacement", "force", "resistance"]
