from __future__ import annotations

import numpy as np

from axes.axis2_architecture_scaling.cell_context import CellContext
from axes.axis2_architecture_scaling.tabpfn_cell import load_test_meta_rows, load_train_meta_rows
from lib.logging_setup import get_logger

logger = get_logger(__name__)

BASELINE_MODELS = ("baseline_majority", "baseline_point")


class PointLookupBaseline:
    def __init__(self, context: CellContext | None = None) -> None:
        self.context = context
        self.fit_X: np.ndarray | None = None

    def fit(self, X: np.ndarray | None, y: np.ndarray, points: np.ndarray | None = None) -> PointLookupBaseline:
        self.fit_X = X
        self.classes_, columns = np.unique(np.asarray(y, dtype=int), return_inverse=True)
        if points is None:
            points = self.points_for(X)
        counts: dict[str, np.ndarray] = {}
        for point, column in zip(points, columns):
            counts.setdefault(point, np.zeros(len(self.classes_), dtype=float))[column] += 1.0
        self.point_counts_ = counts
        self.fallback_ = np.zeros(len(self.classes_), dtype=float)
        self.fallback_[np.bincount(columns).argmax()] = 1.0
        logger.info("Point lookup fitted on %d points from %d rows", len(counts), len(columns))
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
            raise ValueError(f"cases ({len(rows)}) do not row-align with the {side} metadata ({len(meta)}).")
        return meta["point"].to_numpy()

    def proba_for_points(self, points: np.ndarray) -> np.ndarray:
        proba = np.vstack([self.point_counts_.get(point, self.fallback_) for point in points])
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.proba_for_points(self.points_for(X))

    def predict_proba_val(self, X_val: np.ndarray, val_local_indices: np.ndarray) -> np.ndarray:
        meta = load_train_meta_rows(self.context.split_dir, val_local_indices)
        return self.proba_for_points(self.points_of(meta, X_val, "val"))
