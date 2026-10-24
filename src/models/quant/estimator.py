"""QUANT estimator in the shared classifier interface."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.constants import RANDOM_STATE
from lib.estimators import BaseTSCEstimator


class QuantEstimator(BaseTSCEstimator):
    """QUANT interval classifier, optionally on GPU or with pasting.

    Parameters
    ----------
    interval_depth : int, default=None
        Depth of the dyadic interval tree. None keeps the QUANT default.
    quantile_divisor : int, default=None
        Interval length divided by this value gives the number of quantiles. None keeps the
        QUANT default.
    random_state : int, default=RANDOM_STATE
        Seed of the extra-trees head.
    n_jobs : int, default=1
        Parallel jobs of the aeon classifier. Unused with pasting.
    use_gpu : bool, default=False
        Compute the QUANT transform on a torch device.
    class_weight : {"balanced"}, dict or None, default=None
        Class weights of the extra-trees head.
    pasting_batch_rows : int, default=None
        Rows per pasting batch. None fits one forest on all rows.

    Attributes
    ----------
    classifier_ : QUANTClassifier or PastingQuantClassifier
        Fitted classifier.

    References
    ----------
    Dempster, A., Schmidt, D. F., & Webb, G. I. (2024). QUANT: A minimalist interval method for
    time series classification. Data Mining and Knowledge Discovery.
    """

    def __init__(
        self,
        interval_depth: int | None = None,
        quantile_divisor: int | None = None,
        random_state: int = RANDOM_STATE,
        n_jobs: int = 1,
        use_gpu: bool = False,
        class_weight: str | dict[str, float] | None = None,
        pasting_batch_rows: int | None = None,
    ) -> None:
        self.interval_depth = interval_depth
        self.quantile_divisor = quantile_divisor
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.use_gpu = use_gpu
        self.class_weight = class_weight
        self.pasting_batch_rows = pasting_batch_rows

    @property
    def supports_sample_weight(self) -> bool:
        """Return False because the extra-trees head uses class weights only."""
        return False

    def fit_model(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None:
        """Fit the pasting or the single-forest QUANT classifier."""
        if self.pasting_batch_rows is not None:
            from models.quant.pasting import PastingQuantClassifier

            clf: Any = PastingQuantClassifier(
                interval_depth=self.interval_depth,
                quantile_divisor=self.quantile_divisor,
                random_state=self.random_state,
                class_weight=self.class_weight,
                use_gpu=self.use_gpu,
                batch_rows=self.pasting_batch_rows,
            )
            clf.fit(np.asarray(X), np.asarray(y))
            self.classifier_ = clf
            return

        from models.quant.models import make_quant

        overrides: dict[str, Any] = {}
        if self.interval_depth is not None:
            overrides["interval_depth"] = self.interval_depth
        if self.quantile_divisor is not None:
            overrides["quantile_divisor"] = self.quantile_divisor
        if self.class_weight is not None:
            overrides["class_weight"] = self.class_weight
        clf = make_quant(random_state=self.random_state, n_jobs=self.n_jobs, use_gpu=self.use_gpu, **overrides)
        clf.fit(np.asarray(X), np.asarray(y))
        self.classifier_ = clf

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return predicted labels of shape (n_samples,)."""
        return np.asarray(self.classifier_.predict(np.asarray(X)))

    def predict_proba(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return class probabilities of shape (n_samples, n_classes)."""
        return np.asarray(self.classifier_.predict_proba(np.asarray(X)))
