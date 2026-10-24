from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lib.estimators import BaseTSCEstimator
from lib.logging_setup import get_logger
from models.hybrid_ensemble.voting import hard_vote, votes_to_proba

logger = get_logger(__name__)

DEFAULT_TIE_BREAK_NAME = "quant"


class HybridEnsembleEstimator(BaseTSCEstimator):
    def __init__(
        self,
        base_learners: list[tuple[str, Any]],
        tie_break_name: str = DEFAULT_TIE_BREAK_NAME,
    ) -> None:
        self.base_learners = base_learners
        self.tie_break_name = tie_break_name

    @property
    def supports_sample_weight(self) -> bool:
        return False

    def resolve_base_learners(self) -> list[tuple[str, Any]]:
        return [(name, estimator) for name, estimator in self.base_learners]

    def fit(
        self,
        X: pd.DataFrame | NDArray[Any],
        y: NDArray[Any],
        sample_weight: NDArray[Any] | None = None,
    ) -> HybridEnsembleEstimator:
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        if sample_weight is not None and not self.supports_sample_weight:
            logger.warning("%s ignores sample_weight (unsupported by the wrapped model).", type(self).__name__)
            sample_weight = None
        self.fit_model(X, y, sample_weight)
        self.is_fitted_ = True
        return self

    def fit_model(self, X: pd.DataFrame | NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None:
        y = np.asarray(y)
        base_learners = self.resolve_base_learners()

        for _, estimator in base_learners:
            estimator.fit(X, y)
        self.base_learners_ = base_learners
        self.tie_break_index_ = self.resolve_tie_break_index(base_learners)

    def resolve_tie_break_index(self, base_learners: list[tuple[str, Any]]) -> int:
        names = [name for name, _ in base_learners]
        if self.tie_break_name in names:
            return names.index(self.tie_break_name)
        logger.warning(
            "tie_break_name %r not among base learners %s; defaulting to the first learner.",
            self.tie_break_name,
            names,
        )
        return 0

    def base_learner_predictions(self, X: pd.DataFrame | NDArray[Any]) -> NDArray[Any]:
        return np.vstack([estimator.predict(X) for _, estimator in self.base_learners_])

    def predict(self, X: pd.DataFrame | NDArray[Any]) -> NDArray[Any]:
        return hard_vote(self.base_learner_predictions(X), self.tie_break_index_)

    def predict_proba(self, X: pd.DataFrame | NDArray[Any]) -> NDArray[Any]:
        return votes_to_proba(self.base_learner_predictions(X), self.classes_)
