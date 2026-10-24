"""Conversion of signal columns to 3-D arrays and per-series scaling."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler

from lib.logging_setup import get_logger

logger = get_logger(__name__)


def normalize_series(series: NDArray[Any], norm_type: str | None) -> NDArray[Any]:
    """Scale one series by ``norm_type``.

    ``"z-norm"`` and ``"min-max"`` are supported. Any other value returns
    ``series`` unchanged.
    """
    if norm_type == "z-norm":
        return cast("NDArray[Any]", apply_znorm_to_series(series))
    if norm_type == "min-max":
        return cast("NDArray[Any]", apply_minmax_to_series(series))
    return series


def pad_or_truncate(series: NDArray[Any], target_len: int) -> NDArray[Any]:
    """Zero-pad at the end or truncate a 1-D series to ``target_len``."""
    current_len = len(series)
    if current_len == target_len:
        return series
    if current_len > target_len:
        return series[:target_len]
    out = np.zeros(target_len, dtype=series.dtype)
    out[:current_len] = series
    return out


def build_tensor(
    df: pd.DataFrame,
    channel_columns: list[str],
    target_len: int,
    apply_znorm: bool = True,
) -> NDArray[Any]:
    """Stack signal columns into a float32 array.

    Parameters
    ----------
    df : DataFrame
        One row per sample. Each channel cell holds a 1-D series.
    channel_columns : list of str
        Columns in channel order.
    target_len : int
        Required series length.
    apply_znorm : bool, default=True
        Z-normalize each series on its own.

    Returns
    -------
    ndarray of shape (n_samples, n_channels, target_len)

    Raises
    ------
    ValueError
        If a series length differs from ``target_len``.
    """
    n_samples = len(df)
    X = np.zeros((n_samples, len(channel_columns), target_len), dtype=np.float32)
    for ch_idx, channel in enumerate(channel_columns):
        col_values = df[channel].values
        for row_idx in range(n_samples):
            series = np.asarray(col_values[row_idx], dtype=np.float64)
            if len(series) != target_len:
                raise ValueError(f"{channel}[{row_idx}]: expected length {target_len}, got {len(series)}.")
            if apply_znorm:
                series = cast("NDArray[np.float64]", apply_znorm_to_series(series))
            X[row_idx, ch_idx, :] = series.astype(np.float32, copy=False)
    return X


def convert_to_3d_array(df: pd.DataFrame, feature_columns: list[str], norm_type: str | None = None) -> NDArray[Any]:
    """Stack signal columns into a float32 3-D array with optional scaling.

    The first series of ``feature_columns[0]`` sets the length. Other series are
    zero-padded or truncated to it. ``norm_type`` is passed to
    ``normalize_series``.
    """
    n_samples = len(df)
    n_channels = len(feature_columns)
    n_timepoints = len(df[feature_columns[0]].iloc[0])

    X = np.zeros((n_samples, n_channels, n_timepoints), dtype=np.float32)

    for i, column in enumerate(feature_columns):
        for j, series in enumerate(df[column].values):
            series = normalize_series(series, norm_type)
            X[j, i, :] = pad_or_truncate(series, n_timepoints)

    return X


def validate_and_convert_series(series_data: NDArray[Any] | list[Any]) -> NDArray[np.float64] | None:
    """Return the series as a float array, or None if empty or not array-like."""
    if not isinstance(series_data, (list, np.ndarray)) or len(series_data) == 0:
        return None
    return np.array(series_data, dtype=float)


def apply_znorm_to_series(series_data: NDArray[Any] | list[Any]) -> NDArray[Any] | list[Any]:
    """Z-normalize one series.

    Constant series become zeros. Empty or non-array input is returned unchanged.
    """
    series_array = validate_and_convert_series(series_data)
    if series_array is None:
        return series_data
    if np.std(series_array) == 0:
        return np.zeros_like(series_array)
    return cast("NDArray[Any]", zscore(series_array))


def apply_minmax_to_series(series_data: NDArray[Any] | list[Any]) -> NDArray[Any] | list[Any]:
    """Scale one series to [0, 1].

    Constant series become zeros. Empty or non-array input is returned unchanged.
    """
    series_array = validate_and_convert_series(series_data)
    if series_array is None:
        return series_data
    min_val = np.min(series_array)
    max_val = np.max(series_array)
    if max_val == min_val:
        return np.zeros_like(series_array)
    return (series_array - min_val) / (max_val - min_val)


class TimeSeriesScaler:
    """Standardize each channel with statistics pooled over samples and time.

    Input arrays have shape (n_samples, n_channels, n_timepoints).

    Attributes
    ----------
    scalers : list of StandardScaler or None
        One scaler per channel. None before ``fit``.
    n_channels : int or None
        Number of channels seen in ``fit``.
    """

    def __init__(self) -> None:
        self.scalers: list[StandardScaler] | None = None
        self.n_channels: int | None = None

    def fit(self, X: NDArray[Any]) -> TimeSeriesScaler:
        """Fit one ``StandardScaler`` per channel."""
        self.n_channels = X.shape[1]
        self.scalers = []

        for channel in range(self.n_channels):
            channel_data = X[:, channel, :].flatten().reshape(-1, 1)
            scaler = StandardScaler()
            scaler.fit(channel_data)
            self.scalers.append(scaler)

        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return the scaled array as float32."""
        if self.scalers is None or self.n_channels is None:
            raise ValueError("Scaler not fitted. Call fit() first.")

        X_scaled = np.zeros_like(X, dtype=np.float32)

        for channel in range(self.n_channels):
            original_shape = X[:, channel, :].shape
            channel_data = X[:, channel, :].flatten().reshape(-1, 1)
            channel_scaled = self.scalers[channel].transform(channel_data)
            X_scaled[:, channel, :] = channel_scaled.reshape(original_shape)

        return X_scaled

    def fit_transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Fit on ``X`` and return it scaled."""
        return self.fit(X).transform(X)
