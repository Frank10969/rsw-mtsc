"""Class probabilities from classifier scores and chunked prediction."""

from __future__ import annotations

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


def predict_in_chunks(
    predict_fn: Callable[[NDArray[Any]], NDArray[Any]], x: NDArray[Any], chunk_rows: int
) -> NDArray[Any]:
    """Return ``predict_fn`` applied to ``x`` in chunks of at most ``chunk_rows`` rows.

    Outputs are concatenated along the first axis. Garbage collection runs after
    each chunk to limit peak memory.
    """
    if len(x) <= chunk_rows:  # direct call, no chunk copies
        return predict_fn(x)
    parts = []
    for start in range(0, len(x), chunk_rows):
        parts.append(predict_fn(x[start : start + chunk_rows]))
        gc.collect()  # frees the chunk intermediates before the next chunk
    return np.concatenate(parts)


__all__ = ["predict_in_chunks", "scores_to_proba", "softmax"]
