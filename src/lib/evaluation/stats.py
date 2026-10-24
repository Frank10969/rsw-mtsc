"""Paired bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import bootstrap

from lib.constants import RANDOM_STATE

ALPHA_DEFAULT = 0.05
BOOTSTRAP_RESAMPLES_DEFAULT = 5000
BOOTSTRAP_BATCH_DEFAULT = 100


@dataclass(frozen=True)
class InferenceSettings:
    """Settings for bootstrap inference.

    Parameters
    ----------
    alpha : float, default=ALPHA_DEFAULT
        Significance level; intervals have confidence level ``1 - alpha``.
    n_resamples : int, default=BOOTSTRAP_RESAMPLES_DEFAULT
        Number of bootstrap resamples.
    seed : int, default=RANDOM_STATE
        Seed of the resampling generator.
    """

    alpha: float = ALPHA_DEFAULT
    n_resamples: int = BOOTSTRAP_RESAMPLES_DEFAULT
    seed: int = RANDOM_STATE


def paired_bootstrap_difference(
    data: Sequence[ArrayLike],
    statistic: Callable[..., Any],
    alpha: float = ALPHA_DEFAULT,
    n_resamples: int = BOOTSTRAP_RESAMPLES_DEFAULT,
    batch: int = BOOTSTRAP_BATCH_DEFAULT,
    seed: int = RANDOM_STATE,
) -> dict[str, float]:
    """Return a paired statistic with a percentile bootstrap interval.

    Parameters
    ----------
    data : sequence of array-like
        Paired samples of equal length; each resample draws the same indices from
        every sample.
    statistic : callable
        Called as ``statistic(*arrays)``, for example the difference of two scores.
    alpha : float, default=ALPHA_DEFAULT
        Intervals have confidence level ``1 - alpha``.
    n_resamples : int, default=BOOTSTRAP_RESAMPLES_DEFAULT
        Number of bootstrap resamples.
    batch : int, default=BOOTSTRAP_BATCH_DEFAULT
        Resamples per vectorized call of ``statistic``.
    seed : int, default=RANDOM_STATE
        Seed of the resampling generator.

    Returns
    -------
    dict of str to float
        ``difference`` (statistic on the full data), ``ci_low``, ``ci_high``,
        ``standard_error``, ``confidence_level`` and ``n_resamples``.
    """
    arrays = tuple(np.asarray(item) for item in data)
    confidence_level = 1.0 - alpha
    result = bootstrap(
        arrays,
        statistic,
        paired=True,
        method="percentile",
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        batch=batch,
        rng=seed,
    )
    return {
        "difference": float(statistic(*arrays)),
        "ci_low": float(result.confidence_interval.low),
        "ci_high": float(result.confidence_interval.high),
        "standard_error": float(result.standard_error),
        "confidence_level": confidence_level,
        "n_resamples": n_resamples,
    }
