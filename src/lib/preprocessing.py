from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import zscore
from sklearn.base import BaseEstimator, TransformerMixin

from lib.logging_setup import get_logger
from lib.tensors import TimeSeriesScaler

logger = get_logger(__name__)

PRE_PHASE_LENGTH = 100
POST_PHASE_LENGTH = 150


def nan_timeseries_mask(df: pd.DataFrame, channel_columns: list[str]) -> NDArray[np.bool_]:
    nan_mask = np.zeros(len(df), dtype=bool)
    for column in channel_columns:
        if column not in df.columns:
            continue
        for row_index, arr in enumerate(df[column].values):
            if np.any(np.isnan(arr)):
                nan_mask[row_index] = True
    return nan_mask


def apply_main_trim(X: NDArray[Any], n_trim_start: int, n_trim_end: int) -> NDArray[Any]:
    timesteps = X.shape[2]
    if n_trim_start + n_trim_end >= timesteps:
        raise ValueError(
            f"MAIN trim ({n_trim_start}+{n_trim_end}) leaves no timesteps for a length-{timesteps} series."
        )
    return X[:, :, n_trim_start : timesteps - n_trim_end]


class MainTrimmer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    def __init__(self, n_trim_start: int = PRE_PHASE_LENGTH, n_trim_end: int = POST_PHASE_LENGTH):
        self.n_trim_start = n_trim_start
        self.n_trim_end = n_trim_end

    def fit(self, X: NDArray[Any], y: Any = None) -> MainTrimmer:
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        return apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)


class P1PadAligner(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    def __init__(self, target_len: int | None = None):
        self.target_len = target_len

    def fit(self, X: NDArray[Any], y: Any = None) -> P1PadAligner:
        self.target_len_ = self.target_len if self.target_len is not None else np.asarray(X).shape[2]
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        X = np.asarray(X)
        n_samples, n_channels, timesteps = X.shape
        target = self.target_len_
        if timesteps == target:
            return X.astype(np.float32, copy=False)
        out = np.zeros((n_samples, n_channels, target), dtype=np.float32)
        keep = min(timesteps, target)
        out[:, :, :keep] = X[:, :, :keep]
        return out


class P2MainGlobalZ(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    def __init__(self, n_trim_start: int = PRE_PHASE_LENGTH, n_trim_end: int = POST_PHASE_LENGTH):
        self.n_trim_start = n_trim_start
        self.n_trim_end = n_trim_end

    def fit(self, X: NDArray[Any], y: Any = None) -> P2MainGlobalZ:
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)
        self.scaler_ = TimeSeriesScaler().fit(trimmed)
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)
        return self.scaler_.transform(trimmed)


class P3MainLocalZ(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    def __init__(self, n_trim_start: int = PRE_PHASE_LENGTH, n_trim_end: int = POST_PHASE_LENGTH):
        self.n_trim_start = n_trim_start
        self.n_trim_end = n_trim_end

    def fit(self, X: NDArray[Any], y: Any = None) -> P3MainLocalZ:
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            normalized: NDArray[Any] = zscore(trimmed, axis=2, ddof=0)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        return normalized.astype(np.float32)


class P4MainPointZ(BaseEstimator):  # type: ignore[misc]
    def __init__(self, n_trim_start: int = PRE_PHASE_LENGTH, n_trim_end: int = POST_PHASE_LENGTH):
        self.n_trim_start = n_trim_start
        self.n_trim_end = n_trim_end

    def fit(self, X: NDArray[Any], point_ids: Any) -> P4MainPointZ:
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)
        points = np.asarray(point_ids).astype(str)
        if len(points) != trimmed.shape[0]:
            raise ValueError(f"point_ids length {len(points)} != n_samples {trimmed.shape[0]}")
        self.global_scaler_ = TimeSeriesScaler().fit(trimmed)
        self.point_scalers_ = {p: TimeSeriesScaler().fit(trimmed[points == p]) for p in np.unique(points)}
        return self

    def transform(self, X: NDArray[Any], point_ids: Any) -> NDArray[Any]:
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)
        points = np.asarray(point_ids).astype(str)
        if len(points) != trimmed.shape[0]:
            raise ValueError(f"point_ids length {len(points)} != n_samples {trimmed.shape[0]}")
        out = np.zeros_like(trimmed, dtype=np.float32)
        orphans = 0
        for p in np.unique(points):
            mask = points == p
            scaler = self.point_scalers_.get(p)
            if scaler is None:
                scaler = self.global_scaler_
                orphans += int(mask.sum())
            out[mask] = scaler.transform(trimmed[mask])
        self.orphan_fallback_count_ = orphans
        self.orphan_fallback_fraction_ = orphans / len(points) if len(points) else 0.0
        if orphans:
            logger.info(
                "P4MainPointZ: %d/%d welds (%.2f%%) from unseen points -> global fallback",
                orphans,
                len(points),
                100 * self.orphan_fallback_fraction_,
            )
        return out
