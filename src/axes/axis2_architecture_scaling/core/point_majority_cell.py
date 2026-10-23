from __future__ import annotations

import numpy as np

from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.cell_layout import load_test_meta_rows, load_train_meta_rows
from models.point_majority.estimator import PointLookupBaseline


class PointMajorityCellEstimator:
    def __init__(self, context: CellContext) -> None:
        self.context = context
        self.fit_X: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> PointMajorityCellEstimator:
        self.fit_X = X
        self.baseline = PointLookupBaseline().fit(y, self.points_for(X))
        self.classes_ = self.baseline.classes_
        return self

    def points_for(self, X: np.ndarray) -> np.ndarray:
        train_side = X is self.fit_X
        meta = (
            load_train_meta_rows(self.context.split_dir, self.context.local_indices)
            if train_side
            else load_test_meta_rows(self.context.split_dir)
        )
        return self.points_of(meta, X, "train" if train_side else "test")

    def points_of(self, meta, rows: np.ndarray, side: str) -> np.ndarray:
        if len(meta) != len(rows):
            raise ValueError(f"row mismatch: cases {len(rows)}, {side} metadata {len(meta)}")
        return meta["point"].to_numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.baseline.proba_for_points(self.points_for(X))
