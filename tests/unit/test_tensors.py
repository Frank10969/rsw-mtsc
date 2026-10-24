from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib.tensors import TimeSeriesScaler, apply_minmax_to_series, apply_znorm_to_series, convert_to_3d_array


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


def test_convert_to_3d_array_shape_no_norm() -> None:
    df = make_channel_dataframe(n_samples=4, seq_len=8)
    X = convert_to_3d_array(df, ["ALL_Current", "ALL_Voltage"])
    assert X.shape == (4, 2, 8)
    assert X.dtype == np.float32


def test_convert_to_3d_array_pads_shorter_sequences() -> None:
    df = pd.DataFrame(
        {
            "ALL_Current": [np.array([1.0, 2.0, 3.0, 4.0]), np.array([5.0, 6.0])],
            "ALL_Voltage": [np.array([7.0, 8.0, 9.0, 10.0]), np.array([11.0, 12.0])],
        }
    )
    X = convert_to_3d_array(df, ["ALL_Current", "ALL_Voltage"])
    assert X.shape == (2, 2, 4)
    assert np.array_equal(X[1, 0], np.array([5.0, 6.0, 0.0, 0.0], dtype=np.float32))


def test_convert_to_3d_array_truncates_longer_sequences() -> None:
    df = pd.DataFrame(
        {
            "ALL_Current": [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0, 7.0, 8.0])],
        }
    )
    X = convert_to_3d_array(df, ["ALL_Current"])
    assert X.shape == (2, 1, 3)
    assert np.array_equal(X[1, 0], np.array([4.0, 5.0, 6.0], dtype=np.float32))


def test_convert_to_3d_array_with_znorm() -> None:
    df = pd.DataFrame({"ALL_Current": [np.array([1.0, 2.0, 3.0, 4.0, 5.0])]})
    X = convert_to_3d_array(df, ["ALL_Current"], norm_type="z-norm")
    assert X[0, 0].mean() == pytest.approx(0.0, abs=1e-6)
    assert X[0, 0].std() == pytest.approx(1.0, rel=1e-5)


def test_convert_to_3d_array_with_minmax() -> None:
    df = pd.DataFrame({"ALL_Current": [np.array([1.0, 2.0, 3.0, 4.0, 5.0])]})
    X = convert_to_3d_array(df, ["ALL_Current"], norm_type="min-max")
    assert X[0, 0].min() == pytest.approx(0.0)
    assert X[0, 0].max() == pytest.approx(1.0)


def test_apply_znorm_zero_std_returns_zeros() -> None:
    out = apply_znorm_to_series(np.array([3.0, 3.0, 3.0]))
    assert np.allclose(out, 0.0)


def test_apply_znorm_normal_case() -> None:
    out = apply_znorm_to_series(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert out.mean() == pytest.approx(0.0, abs=1e-9)
    assert out.std() == pytest.approx(1.0, rel=1e-5)


def test_apply_minmax_equal_bounds_returns_zeros() -> None:
    out = apply_minmax_to_series(np.array([7.0, 7.0, 7.0]))
    assert np.allclose(out, 0.0)


def test_apply_minmax_normal_case() -> None:
    out = apply_minmax_to_series(np.array([10.0, 20.0, 30.0]))
    assert out[0] == pytest.approx(0.0)
    assert out[-1] == pytest.approx(1.0)


def test_time_series_scaler_fit_transform_roundtrip() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(loc=5.0, scale=2.0, size=(20, 3, 16)).astype(np.float32)

    scaler = TimeSeriesScaler()
    X_scaled = scaler.fit_transform(X)

    assert X_scaled.shape == X.shape
    for channel_index in range(X.shape[1]):
        channel = X_scaled[:, channel_index, :]
        assert channel.mean() == pytest.approx(0.0, abs=1e-5)
        assert channel.std() == pytest.approx(1.0, rel=1e-3)


def test_time_series_scaler_transform_without_fit_raises() -> None:
    scaler = TimeSeriesScaler()
    with pytest.raises(ValueError):
        scaler.transform(np.zeros((2, 3, 4)))


def hand_rolled_znorm(series: np.ndarray) -> np.ndarray:
    series = np.array(series, dtype=float)
    return (series - np.mean(series)) / np.std(series)


def test_znorm_matches_reference_normal() -> None:
    series = [1.0, 2.0, 3.0, 4.0, 10.0]
    np.testing.assert_allclose(apply_znorm_to_series(series), hand_rolled_znorm(series))


def test_znorm_zero_std_returns_zeros() -> None:
    np.testing.assert_array_equal(apply_znorm_to_series([5.0, 5.0, 5.0]), np.zeros(3))


def test_znorm_invalid_input_returned_unchanged() -> None:
    assert apply_znorm_to_series("not a series") == "not a series"
    assert apply_znorm_to_series([]) == []
