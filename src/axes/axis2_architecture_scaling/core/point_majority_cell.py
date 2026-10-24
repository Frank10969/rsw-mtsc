"""Cell wrapper for the point-majority baseline."""

from __future__ import annotations

import numpy as np

from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.cell_layout import load_test_meta_rows, load_train_meta_rows
from models.point_majority.estimator import PointLookupBaseline


class PointMajorityCellEstimator:
    """Baseline that predicts the training class distribution of each point.

    Points unseen in training get the overall majority class.

    Parameters
    ----------
    context : CellContext
        Supplies the metadata that maps cases to points.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Encoded labels seen in training.
    """

    def __init__(self, context: CellContext) -> None:
        self.context = context
        self.fit_X: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> PointMajorityCellEstimator:
        """Count classes per point on the training cases."""
        self.fit_X = X
        self.baseline = PointLookupBaseline().fit(y, self.points_for(X))
        self.classes_ = self.baseline.classes_
        return self

    def points_for(self, X: np.ndarray) -> np.ndarray:
        # Identity check: other input than the training tensor is the test split.
        """Return the point of each case in ``X``.

        The training tensor itself reads training metadata; any other ``X`` must be the test split.
        """
        train_side = X is self.fit_X
        meta = (
            load_train_meta_rows(self.context.split_dir, self.context.local_indices)
            if train_side
            else load_test_meta_rows(self.context.split_dir)
        )
        return self.points_of(meta, X, "train" if train_side else "test")

    def points_of(self, meta, rows: np.ndarray, side: str) -> np.ndarray:
        """Return the point column after checking the row count."""
        if len(meta) != len(rows):
            raise ValueError(f"row mismatch: cases {len(rows)}, {side} metadata {len(meta)}")
        return meta["point"].to_numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the most frequent training class of each case's point."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the training class shares of each case's point."""
        return self.baseline.proba_for_points(self.points_for(X))
