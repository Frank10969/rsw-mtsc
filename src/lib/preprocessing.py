"""Main-phase trimming and normalization transformers P1 to P4."""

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
    """Return a row mask, True where any present channel contains NaN."""
    nan_mask = np.zeros(len(df), dtype=bool)
    for column in channel_columns:
        if column not in df.columns:
            continue
        for row_index, arr in enumerate(df[column].values):
            if np.any(np.isnan(arr)):
                nan_mask[row_index] = True
    return nan_mask


def apply_main_trim(X: NDArray[Any], n_trim_start: int, n_trim_end: int) -> NDArray[Any]:
    """Cut ``n_trim_start`` leading and ``n_trim_end`` trailing timesteps.

    ``X`` has shape (n_samples, n_channels, n_timepoints). Raises ValueError if
    no timesteps remain.
    """
    timesteps = X.shape[2]
    if n_trim_start + n_trim_end >= timesteps:
        raise ValueError(
            f"MAIN trim ({n_trim_start}+{n_trim_end}) leaves no timesteps for a length-{timesteps} series."
        )
    return X[:, :, n_trim_start : timesteps - n_trim_end]


class MainTrimmer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Stateless transformer that keeps the main phase of each series.

    Parameters
    ----------
    n_trim_start : int, default=PRE_PHASE_LENGTH
        Leading timesteps to drop.
    n_trim_end : int, default=POST_PHASE_LENGTH
        Trailing timesteps to drop.
    """

    def __init__(self, n_trim_start: int = PRE_PHASE_LENGTH, n_trim_end: int = POST_PHASE_LENGTH):
        self.n_trim_start = n_trim_start
        self.n_trim_end = n_trim_end

    def fit(self, X: NDArray[Any], y: Any = None) -> MainTrimmer:
        """Return self, since nothing is learned."""
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return the trimmed series."""
        return apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)


class P1PadAligner(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Zero-pad or truncate series at the end to a common length.

    Parameters
    ----------
    target_len : int, default=None
        Output length. None takes the length seen in ``fit``.

    Attributes
    ----------
    target_len_ : int
        Output length used by ``transform``.
    """

    def __init__(self, target_len: int | None = None):
        self.target_len = target_len

    def fit(self, X: NDArray[Any], y: Any = None) -> P1PadAligner:
        """Fix the output length."""
        self.target_len_ = self.target_len if self.target_len is not None else np.asarray(X).shape[2]
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return float32 series of length ``target_len_``."""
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
    """Trim to the main phase and z-normalize channels with training statistics.

    Mean and std of each channel are pooled over all training samples and
    timesteps.

    Parameters
    ----------
    n_trim_start : int, default=PRE_PHASE_LENGTH
        Leading timesteps to drop.
    n_trim_end : int, default=POST_PHASE_LENGTH
        Trailing timesteps to drop.

    Attributes
    ----------
    scaler_ : TimeSeriesScaler
        Per-channel scaler fitted on the trimmed training series.
    """

    def __init__(self, n_trim_start: int = PRE_PHASE_LENGTH, n_trim_end: int = POST_PHASE_LENGTH):
        self.n_trim_start = n_trim_start
        self.n_trim_end = n_trim_end

    def fit(self, X: NDArray[Any], y: Any = None) -> P2MainGlobalZ:
        """Fit the per-channel scaler on the trimmed series."""
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)
        self.scaler_ = TimeSeriesScaler().fit(trimmed)
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return the trimmed series scaled with the training statistics."""
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)
        return self.scaler_.transform(trimmed)


class P3MainLocalZ(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Trim to the main phase and z-normalize each series on its own.

    Each sample and channel uses its own mean and std over time. Constant series
    become 0. Nothing is learned in ``fit``.

    Parameters
    ----------
    n_trim_start : int, default=PRE_PHASE_LENGTH
        Leading timesteps to drop.
    n_trim_end : int, default=POST_PHASE_LENGTH
        Trailing timesteps to drop.
    """

    def __init__(self, n_trim_start: int = PRE_PHASE_LENGTH, n_trim_end: int = POST_PHASE_LENGTH):
        self.n_trim_start = n_trim_start
        self.n_trim_end = n_trim_end

    def fit(self, X: NDArray[Any], y: Any = None) -> P3MainLocalZ:
        """Return self, since nothing is learned."""
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return trimmed float32 series normalized per sample and channel."""
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            normalized: NDArray[Any] = zscore(trimmed, axis=2, ddof=0)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        return normalized.astype(np.float32)


class P4MainPointZ(BaseEstimator):  # type: ignore[misc]
    """Trim to the main phase and z-normalize each channel within each weld point.

    Samples from points unseen in ``fit`` use the global scaler.

    Parameters
    ----------
    n_trim_start : int, default=PRE_PHASE_LENGTH
        Leading timesteps to drop.
    n_trim_end : int, default=POST_PHASE_LENGTH
        Trailing timesteps to drop.

    Attributes
    ----------
    global_scaler_ : TimeSeriesScaler
        Fitted on all trimmed training series.
    point_scalers_ : dict of str to TimeSeriesScaler
        One scaler per training point.
    orphan_fallback_count_ : int
        Samples of the last ``transform`` call scaled with the global scaler.
    orphan_fallback_fraction_ : float
        The same count as a fraction of samples.
    """

    def __init__(self, n_trim_start: int = PRE_PHASE_LENGTH, n_trim_end: int = POST_PHASE_LENGTH):
        self.n_trim_start = n_trim_start
        self.n_trim_end = n_trim_end

    def fit(self, X: NDArray[Any], point_ids: Any) -> P4MainPointZ:
        """Fit the global scaler and one scaler per point.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_channels, n_timepoints)
            Training series.
        point_ids : array-like of shape (n_samples,)
            Weld point of each sample, compared as strings.

        Returns
        -------
        self : P4MainPointZ
        """
        trimmed = apply_main_trim(np.asarray(X), self.n_trim_start, self.n_trim_end)
        points = np.asarray(point_ids).astype(str)
        if len(points) != trimmed.shape[0]:
            raise ValueError(f"point_ids length {len(points)} != n_samples {trimmed.shape[0]}")
        self.global_scaler_ = TimeSeriesScaler().fit(trimmed)
        self.point_scalers_ = {p: TimeSeriesScaler().fit(trimmed[points == p]) for p in np.unique(points)}
        return self

    def transform(self, X: NDArray[Any], point_ids: Any) -> NDArray[Any]:
        """Scale each sample with its point scaler, or the global one if unseen.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_channels, n_timepoints)
            Series to scale.
        point_ids : array-like of shape (n_samples,)
            Weld point of each sample, compared as strings.

        Returns
        -------
        ndarray of shape (n_samples, n_channels, n_timepoints_trimmed)
            Float32 series.
        """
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
