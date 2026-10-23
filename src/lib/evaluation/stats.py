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
