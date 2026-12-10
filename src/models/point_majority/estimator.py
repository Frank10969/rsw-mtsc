"""Per-point majority-class lookup baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix

from lib.evaluation.metrics import metric_record
from lib.logging_setup import get_logger

logger = get_logger(__name__)

GROUP_COL = "defect_group"
POINT_COL = "point"


class PointLookupBaseline:
    """Predict the class frequencies observed for each point during training.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted integer labels seen in ``fit``.
    point_counts_ : dict
        Maps each point to its class counts, ndarray of shape (n_classes,).
    fallback_ : ndarray of shape (n_classes,)
        One-hot vector of the overall majority class, used for unseen points.
    """

    def fit(self, y: NDArray[Any], points: NDArray[Any]) -> PointLookupBaseline:
        """Count class labels per point.

        Parameters
        ----------
        y : ndarray of shape (n_samples,)
            Labels, cast to int.
        points : ndarray of shape (n_samples,)
            Point identifier of each sample.

        Returns
        -------
        self : PointLookupBaseline
            Fitted baseline.
        """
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
        """Return normalized class counts of shape (n_points, n_classes).

        Points not seen in ``fit`` receive ``fallback_``.
        """
        proba = np.vstack([self.point_counts_.get(point, self.fallback_) for point in points])
        normalized: NDArray[Any] = proba / proba.sum(axis=1, keepdims=True)
        return normalized


def point_majority_lookup(train: pd.DataFrame, classes: list[str]) -> tuple[pd.Series, list[str]]:
    """Return the majority class name per point and the points with tied counts.

    Parameters
    ----------
    train : DataFrame
        Training rows with columns ``GROUP_COL`` and ``POINT_COL``.
    classes : list of str
        Class names. Their order defines the label indices and settles ties.

    Returns
    -------
    lookup : Series
        Majority class name, indexed by point.
    tied_points : list
        Sorted points whose highest count is shared by several classes.
    """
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


def score_point_majority(
    name: str, train: pd.DataFrame, test: pd.DataFrame, classes: list[str]
) -> tuple[dict[str, Any], dict[str, int]]:
    """Score the point-majority lookup on test welds, falling back to the train majority class.

    Parameters
    ----------
    name : str
        Reference name stored in the metric record.
    train, test : DataFrame
        Welds with columns ``GROUP_COL`` and ``POINT_COL``.
    classes : list of str
        Sorted class names. They order the confusion matrix and settle ties.

    Returns
    -------
    record : dict
        Metric record with confusion matrix, without point coverage counts.
    points : dict
        Point coverage counts, to be stored by the caller under ``"points"``.
    """
    fallback = str(train[GROUP_COL].value_counts().idxmax())
    lookup, tied_points = point_majority_lookup(train, classes)
    predicted = test[POINT_COL].map(lookup)
    # test points without train welds take the train majority class
    orphan_points = test.loc[predicted.isna(), POINT_COL].unique()
    predicted = predicted.fillna(fallback).astype(str)

    y_true = test[GROUP_COL].astype(str)
    record = metric_record(name, confusion_matrix(y_true, predicted, labels=classes), classes)
    points = {
        "train_points": len(lookup),
        "test_points": int(test[POINT_COL].nunique()),
        "points_with_tie": len(tied_points),
        "points_without_train_support": len(orphan_points),
        "test_cases_without_train_support": int((~test[POINT_COL].isin(lookup.index)).sum()),
    }
    return record, points
