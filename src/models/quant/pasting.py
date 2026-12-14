"""QUANT with extra trees grown on stratified row batches (pasting).

The batch-wise growing with ``warm_start`` is adapted from ``code/quant.py`` of
https://github.com/angus924/aaltd2024/tree/b6baa47, licensed under GPL-3.0. Modified in 2026
with stratified row batches, class weights, the remainder of the tree count on the last batch,
chunked prediction and the QUANT transform of aeon or its torch-device variant.
This file is licensed under GPL-3.0-only, see ``LICENSES/GPL-3.0-only.txt``.

References
----------
Dempster, A., Tan, C. W., Miller, L., Foumani, N. M., Schmidt, D. F., & Webb, G. I. (2024).
Highly scalable time series classification for very large datasets. AALTD 2024.
"""

from __future__ import annotations

import math
from typing import Any, cast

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
    """Return balanced per-class weights for any string, else the input unchanged."""
    if isinstance(class_weight, str):
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
        return dict(zip(classes, weights))
    return class_weight


DEFAULT_PASTING_BATCH_ROWS = 100_000


def stratified_row_batches(y: NDArray[Any], batch_rows: int, random_state: int) -> list[NDArray[Any]]:
    """Split row indices into disjoint stratified batches of ``batch_rows`` rows.

    Parameters
    ----------
    y : ndarray of shape (n_samples,)
        Class labels.
    batch_rows : int
        Target rows per batch.
    random_state : int
        Seed of the shuffled split.

    Returns
    -------
    list of ndarray
        Row indices per batch. The batch count is capped by the smallest class size so that every
        batch holds every class. A single batch holds all rows.
    """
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
    """QUANT classifier whose trees are grown batch by batch to bound memory.

    Parameters
    ----------
    interval_depth : int or None
        Depth of the dyadic interval tree. None means ``QUANT_INTERVAL_DEPTH_DEFAULT``.
    quantile_divisor : int or None
        Quantile divisor. None means ``QUANT_QUANTILE_DIVISOR_DEFAULT``.
    random_state : int
        Seed of the batch split and the trees.
    class_weight : str, dict or None
        Any string means balanced weights computed on all rows. None means no weights.
    use_gpu : bool
        Compute the QUANT transform on a torch device.
    batch_rows : int
        Rows per training batch and per prediction chunk.

    Attributes
    ----------
    transformer_ : QUANTTransformer
        Transform fitted on the first batch.
    estimator_ : ExtraTreesClassifier
        Forest with ``QUANT_N_ESTIMATORS`` trees, each grown on one batch.
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.

    References
    ----------
    Breiman, L. (1999). Pasting small votes for classification in large databases and on-line.
    Machine Learning.

    Dempster, A., Schmidt, D. F., & Webb, G. I. (2024). QUANT: A minimalist interval method for
    time series classification. Data Mining and Knowledge Discovery.

    Dempster, A., et al. (2025). MONSTER: Monash Scalable Time Series Evaluation
    Repository.
    """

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
        """Return an unfitted QUANT transform for CPU or device."""
        depth = self.interval_depth if self.interval_depth is not None else QUANT_INTERVAL_DEPTH_DEFAULT
        divisor = self.quantile_divisor if self.quantile_divisor is not None else QUANT_QUANTILE_DIVISOR_DEFAULT
        if self.use_gpu:
            from models.quant.gpu_quant import QUANTTransformerGPU

            return QUANTTransformerGPU(interval_depth=depth, quantile_divisor=divisor)
        from aeon.transformations.collection.interval_based import QUANTTransformer

        return QUANTTransformer(interval_depth=depth, quantile_divisor=divisor)

    def fit(self, X: NDArray[Any], y: NDArray[Any]) -> PastingQuantClassifier:
        """Grow the forest batch by batch.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_channels, n_timepoints)
            Training series.
        y : ndarray of shape (n_samples,)
            Class labels.

        Returns
        -------
        self : PastingQuantClassifier
            Fitted classifier.
        """
        from aeon.base._base import _clone_estimator

        X = np.asarray(X)
        y = np.asarray(y)
        classes = np.unique(y)
        # weights from all rows keep each batch's trees on the same class weighting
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

        # warm_start keeps earlier trees
        # each fit grows the trees up to n_estimators on this batch only
        batches = stratified_row_batches(y, self.batch_rows, self.random_state)
        num_batches = len(batches)
        per_batch = max(1, QUANT_N_ESTIMATORS // num_batches)
        for i, batch_indices in enumerate(batches):
            if i == num_batches - 1:
                self.estimator_.n_estimators = QUANT_N_ESTIMATORS  # last batch absorbs the division remainder
            else:
                self.estimator_.n_estimators = (i + 1) * per_batch
            x_batch = X[batch_indices]
            # QUANT intervals depend only on series length, so the first batch fits the transform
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
        """Return mean tree probabilities of shape (n_samples, n_classes), in chunks."""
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
        """Return the most probable label per sample."""
        proba = self.predict_proba(X)
        return cast("NDArray[Any]", self.classes_[np.argmax(proba, axis=1)])


__all__ = [
    "DEFAULT_PASTING_BATCH_ROWS",
    "QUANT_N_ESTIMATORS",
    "PastingQuantClassifier",
    "resolve_class_weight",
    "stratified_row_batches",
]
