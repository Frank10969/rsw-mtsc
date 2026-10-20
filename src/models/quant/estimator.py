from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.constants import RANDOM_STATE
from lib.estimators import BaseTSCEstimator


class QuantEstimator(BaseTSCEstimator):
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
        return False

    def fit_model(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None:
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
        return np.asarray(self.classifier_.predict(np.asarray(X)))

    def predict_proba(self, X: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(self.classifier_.predict_proba(np.asarray(X)))
