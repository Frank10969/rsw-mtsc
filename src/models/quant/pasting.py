from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

from models.quant.gpu_quant import EXTRA_TREES_N_JOBS

QUANT_N_ESTIMATORS = 200
QUANT_INTERVAL_DEPTH_DEFAULT = 6
QUANT_QUANTILE_DIVISOR_DEFAULT = 4


def resolve_class_weight(
    class_weight: str | dict[Any, float] | None, classes: NDArray[Any], y: NDArray[Any]
) -> dict[Any, float] | None:
    if isinstance(class_weight, str):
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
        return dict(zip(classes, weights))
    return class_weight


DEFAULT_PASTING_BATCH_ROWS = 100_000


def stratified_row_batches(y: NDArray[Any], batch_rows: int, random_state: int) -> list[NDArray[Any]]:
    n = y.shape[0]
    if batch_rows >= n:
        return [np.arange(n)]
    _, counts = np.unique(y, return_counts=True)
    num_batches = min(math.ceil(n / batch_rows), int(counts.min()))
    if num_batches <= 1:
        return [np.arange(n)]
    skf = StratifiedKFold(n_splits=num_batches, shuffle=True, random_state=random_state)
    return [test_idx for _, test_idx in skf.split(np.zeros(n), y)]


class PastingQuantClassifier:
    def __init__(
        self,
        interval_depth: int | None,
        quantile_divisor: int | None,
        random_state: int,
        class_weight: str | dict[Any, float] | None,
        use_gpu: bool,
        batch_rows: int,
    ) -> None:
        self.interval_depth = interval_depth
        self.quantile_divisor = quantile_divisor
        self.random_state = random_state
        self.class_weight = class_weight
        self.use_gpu = use_gpu
        self.batch_rows = batch_rows

    def build_transformer(self) -> Any:
        depth = self.interval_depth if self.interval_depth is not None else QUANT_INTERVAL_DEPTH_DEFAULT
        divisor = self.quantile_divisor if self.quantile_divisor is not None else QUANT_QUANTILE_DIVISOR_DEFAULT
        if self.use_gpu:
            from models.quant.gpu_quant import QUANTTransformerGPU

            return QUANTTransformerGPU(interval_depth=depth, quantile_divisor=divisor)
        from aeon.transformations.collection.interval_based import QUANTTransformer

        return QUANTTransformer(interval_depth=depth, quantile_divisor=divisor)

    def fit(self, X: NDArray[Any], y: NDArray[Any]) -> PastingQuantClassifier:
        from aeon.base._base import _clone_estimator

        X = np.asarray(X)
        y = np.asarray(y)
        classes = np.unique(y)
        class_weight = resolve_class_weight(self.class_weight, classes, y)
        self.transformer_ = self.build_transformer()
        self.estimator_ = _clone_estimator(
            ExtraTreesClassifier(
                n_estimators=0,
                max_features=0.1,
                criterion="entropy",
                class_weight=class_weight,
                random_state=self.random_state,
                n_jobs=EXTRA_TREES_N_JOBS,
                warm_start=True,
            ),
            self.random_state,
        )

        batches = stratified_row_batches(y, self.batch_rows, self.random_state)
        num_batches = len(batches)
        per_batch = max(1, QUANT_N_ESTIMATORS // num_batches)
        trees_added = 0
        for i, batch_indices in enumerate(batches):
            is_last = i == num_batches - 1
            k = QUANT_N_ESTIMATORS - trees_added if is_last else per_batch
            self.estimator_.n_estimators += k
            trees_added += k
            x_batch = X[batch_indices]
            z = (
                self.transformer_.fit_transform(x_batch, y[batch_indices])
                if i == 0
                else self.transformer_.transform(x_batch)
            )
            self.estimator_.fit(z, y[batch_indices])
            del z, x_batch
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X: NDArray[Any]) -> NDArray[Any]:
        X = np.asarray(X)
        n = X.shape[0]
        proba = np.empty((n, len(self.classes_)), dtype=np.float64)
        for start in range(0, n, self.batch_rows):
            stop = min(start + self.batch_rows, n)
            z = self.transformer_.transform(X[start:stop])
            proba[start:stop] = self.estimator_.predict_proba(z)
            del z
        return proba

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


__all__ = [
    "DEFAULT_PASTING_BATCH_ROWS",
    "QUANT_N_ESTIMATORS",
    "PastingQuantClassifier",
    "resolve_class_weight",
    "stratified_row_batches",
]
