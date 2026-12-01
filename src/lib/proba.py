"""Class probabilities from classifier scores and chunked prediction."""

from __future__ import annotations

import functools
import gc
import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import scipy.special
from numpy.typing import NDArray


def softmax(scores: NDArray[Any]) -> NDArray[Any]:
    """Return row-wise softmax probabilities.

    A 1-D input holds binary decision scores ``s`` and becomes the two columns
    ``[-s, s]`` before the softmax.
    """
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)
    return cast("NDArray[Any]", scipy.special.softmax(scores, axis=1))


def scores_to_proba(classifier: Any, X: NDArray[Any]) -> NDArray[Any] | None:
    """Return ``predict_proba`` output, else the softmax of ``decision_function``.

    Each failing method triggers a warning. None means neither method worked.
    """
    if hasattr(classifier, "predict_proba"):
        try:
            return cast("NDArray[Any]", classifier.predict_proba(X))
        except Exception as e:
            warnings.warn(f"predict_proba failed: {e}")
    if hasattr(classifier, "decision_function"):
        try:
            scores = classifier.decision_function(X)
            return softmax(scores)
        except Exception as e:
            warnings.warn(f"decision_function failed: {e}")
    return None


__all__ = ["chunked", "scores_to_proba", "softmax"]


def chunked(predict_fn: Callable[..., Any], chunk_rows: int) -> Callable[..., Any]:
    """Wrap ``predict_fn`` to run on chunks of at most ``chunk_rows`` rows.

    Outputs are concatenated along the first axis. Garbage collection runs after
    each chunk to limit peak memory.
    """

    @functools.wraps(predict_fn)
    def call(x: NDArray[Any], *args: Any, **kwargs: Any) -> NDArray[Any]:
        if len(x) <= chunk_rows:
            return cast("NDArray[Any]", predict_fn(x, *args, **kwargs))
        parts = []
        for start in range(0, len(x), chunk_rows):
            parts.append(predict_fn(x[start : start + chunk_rows], *args, **kwargs))
            gc.collect()
        return np.concatenate(parts)

    return call
