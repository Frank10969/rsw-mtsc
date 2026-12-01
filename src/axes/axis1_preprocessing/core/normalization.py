"""Channel-wise N1-to-N4 quartile trajectories and descriptive separation ratios."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from axes.axis1_preprocessing.core.pipelines import NORM_LEVELS, PIPELINE_TRANSFORMERS, POINT_PIPELINES
from lib.columns import CHANNEL_COLUMNS
from lib.constants import PHASE_BOUNDARIES
from lib.logging_setup import get_logger

logger = get_logger(__name__)

NORM_PIPELINES: dict[str, str] = {
    "none": "pad_align",
    "global_z": "pad_global_z",
    "instance_z": "pad_instance_z",
    "point_z": "pad_point_z",
}
QUARTILE_PERCENTILES: dict[str, int] = {"q25": 25, "median": 50, "q75": 75}
DEFAULT_CHANNELS: tuple[str, ...] = ("force",)


def transform_channel(norm: str, X_channel: NDArray[Any], point_ids: NDArray[Any]) -> NDArray[Any]:
    """Fit and apply one normalization pipeline on a single-channel 3-D array."""
    pipeline_id = NORM_PIPELINES[norm]
    transformer = PIPELINE_TRANSFORMERS[pipeline_id]()
    if pipeline_id in POINT_PIPELINES:
        transformer.fit(X_channel, point_ids)
        return np.asarray(transformer.transform(X_channel, point_ids))
    transformer.fit(X_channel)
    return np.asarray(transformer.transform(X_channel))


def compute_channel_quartiles(
    matrix: NDArray[Any],
    y: NDArray[Any],
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Compute timestep-wise Q25, median and Q75 per quality class.

    Parameters
    ----------
    matrix : ndarray of shape (n_cases, n_timepoints)
        Single-channel values across welds.
    y : ndarray of shape (n_cases,)
        Integer class codes matching ``class_names``.
    class_names : sequence of str
        Class labels indexed by ``y``.

    Returns
    -------
    DataFrame
        Columns ``quality_class, timestep, q25, median, q75, n``.
    """
    frames: list[pd.DataFrame] = []
    timesteps = np.arange(matrix.shape[1])
    for class_idx, class_name in enumerate(class_names):
        rows = matrix[y == class_idx]
        if not len(rows):
            continue
        quartiles = np.percentile(rows, list(QUARTILE_PERCENTILES.values()), axis=0).astype(np.float64)
        frames.append(
            pd.DataFrame(
                {
                    "quality_class": class_name,
                    "timestep": timesteps,
                    **dict(zip(QUARTILE_PERCENTILES, quartiles, strict=True)),
                    "n": len(rows),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def compute_norm_quartiles(
    X: NDArray[Any],
    y: NDArray[Any],
    point_ids: NDArray[Any],
    class_names: Sequence[str],
    channels: Sequence[str] = DEFAULT_CHANNELS,
) -> pd.DataFrame:
    """Compute N1-to-N4 quartile trajectories channel by channel.

    Parameters
    ----------
    X : ndarray of shape (n_cases, n_channels, n_timepoints)
        Raw channel tensor aligned to ``CHANNEL_COLUMNS``.
    y : ndarray of shape (n_cases,)
        Integer class codes.
    point_ids : ndarray of shape (n_cases,)
        Welding point identifiers used by point-wise normalization ``point_z``.
    class_names : sequence of str
        Class labels indexed by ``y``.
    channels : sequence of str, default=DEFAULT_CHANNELS
        Channel names to evaluate.

    Returns
    -------
    DataFrame
        Long table with ``quality_class, timestep, q25, median, q75, n, norm,
        channel``.
    """
    frames: list[pd.DataFrame] = []
    y_arr = np.asarray(y)
    points = np.asarray(point_ids).astype(str)
    for channel in channels:
        ch_idx = CHANNEL_COLUMNS.index(channel)
        single_channel = np.ascontiguousarray(X[:, [ch_idx], :])
        for norm in NORM_LEVELS:
            logger.info("Computing normalization quartiles: norm=%s, channel=%s", norm, channel)
            transformed = transform_channel(norm, single_channel, points)[:, 0, :]
            frame = compute_channel_quartiles(transformed, y_arr, class_names).assign(norm=norm, channel=channel)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def separation_ratio(quartiles: pd.DataFrame) -> pd.DataFrame:
    """Return ``mean(max_median - min_median) / mean(IQR)`` over MAIN ``[100, 650)``.

    Parameters
    ----------
    quartiles : DataFrame
        Output of :func:`compute_norm_quartiles` (or force-only quartiles).

    Returns
    -------
    DataFrame
        Rows indexed by channel, columns ordered as ``NORM_LEVELS``.
    """
    start, end = PHASE_BOUNDARIES["MAIN"]
    frame = quartiles if "channel" in quartiles.columns else quartiles.assign(channel="force")
    main = frame[(frame["timestep"] >= start) & (frame["timestep"] < end)]
    medians = main.groupby(["norm", "channel", "timestep"])["median"]
    median_span = (medians.max() - medians.min()).groupby(["norm", "channel"]).mean()
    iqr = (main["q75"] - main["q25"]).groupby([main["norm"], main["channel"]]).mean()
    ratios = (median_span / iqr).unstack("norm")
    present_norms = [norm for norm in NORM_LEVELS if norm in ratios.columns]
    return ratios[present_norms]
