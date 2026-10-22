from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lib.logging_setup import get_logger

logger = get_logger(__name__)

GROUP_COL = "defect_group"
POINT_COL = "point"


class PointLookupBaseline:
    def fit(self, y: NDArray[Any], points: NDArray[Any]) -> PointLookupBaseline:
        self.classes_, columns = np.unique(np.asarray(y, dtype=int), return_inverse=True)
        counts: dict[str, NDArray[Any]] = {}
        for point, column in zip(points, columns):
            counts.setdefault(point, np.zeros(len(self.classes_), dtype=float))[column] += 1.0
        self.point_counts_ = counts
        self.fallback_ = np.zeros(len(self.classes_), dtype=float)
        self.fallback_[np.bincount(columns).argmax()] = 1.0
        logger.info("Point lookup fitted on %d points from %d rows", len(counts), len(columns))
        return self

    def proba_for_points(self, points: NDArray[Any]) -> NDArray[Any]:
        proba = np.vstack([self.point_counts_.get(point, self.fallback_) for point in points])
        normalized: NDArray[Any] = proba / proba.sum(axis=1, keepdims=True)
        return normalized


def point_majority_lookup(train: pd.DataFrame, classes: list[str]) -> tuple[pd.Series, list[str]]:
    baseline = PointLookupBaseline().fit(train[GROUP_COL].map(classes.index).to_numpy(), train[POINT_COL].to_numpy())
    names = [classes[index] for index in baseline.classes_]
    lookup = pd.Series(
        {point: names[counts.argmax()] for point, counts in baseline.point_counts_.items()}, name=GROUP_COL, dtype=str
    )
    lookup.index.name = POINT_COL
    tied_points = sorted(
        point for point, counts in baseline.point_counts_.items() if (counts == counts.max()).sum() > 1
    )
    return lookup, tied_points
