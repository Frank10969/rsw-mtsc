"""Hard-voting ensemble over heterogeneous base learners."""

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
    """Hard-voting ensemble with a designated tie-break learner.

    Parameters
    ----------
    base_learners : list of (str, estimator)
        Named estimators with ``fit`` and ``predict``. They are fitted in place, not cloned.
    tie_break_name : str, default=DEFAULT_TIE_BREAK_NAME
        Name of the learner whose prediction decides ties. If no learner has this name, the
        first learner decides.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels seen in ``fit``.
    base_learners_ : list of (str, estimator)
        Fitted base learners.
    tie_break_index_ : int
        Position of the tie-break learner in ``base_learners_``.
    """

    def __init__(
        self,
        base_learners: list[tuple[str, Any]],
        tie_break_name: str = DEFAULT_TIE_BREAK_NAME,
    ) -> None:
        self.base_learners = base_learners
        self.tie_break_name = tie_break_name

    @property
    def supports_sample_weight(self) -> bool:
        """Return False because base learners are fitted without sample weights."""
        return False

    def resolve_base_learners(self) -> list[tuple[str, Any]]:
        """Return a new list holding the configured (name, estimator) pairs."""
        return [(name, estimator) for name, estimator in self.base_learners]

    def fit(
        self,
        X: pd.DataFrame | NDArray[Any],
        y: NDArray[Any],
        sample_weight: NDArray[Any] | None = None,
    ) -> HybridEnsembleEstimator:
        """Fit every base learner on the full training data.

        Parameters
        ----------
        X : DataFrame or ndarray
            Training input, passed unchanged to each base learner.
        y : ndarray of shape (n_samples,)
            Class labels.
        sample_weight : ndarray of shape (n_samples,), default=None
            Ignored. A non-None value logs a warning.

        Returns
        -------
        self : HybridEnsembleEstimator
            Fitted ensemble.
        """
        # Overrides the base fit to keep DataFrame input. Each base learner selects its own view.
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
        """Fit each base learner and resolve the tie-break position."""
        y = np.asarray(y)
        base_learners = self.resolve_base_learners()

        for _, estimator in base_learners:
            estimator.fit(X, y)
        self.base_learners_ = base_learners
        self.tie_break_index_ = self.resolve_tie_break_index(base_learners)

    def resolve_tie_break_index(self, base_learners: list[tuple[str, Any]]) -> int:
        """Return the index of the tie-break learner, or 0 if its name is absent."""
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
        """Return stacked label predictions of shape (n_learners, n_samples)."""
        return np.vstack([estimator.predict(X) for _, estimator in self.base_learners_])

    def predict(self, X: pd.DataFrame | NDArray[Any]) -> NDArray[Any]:
        """Return the majority label per sample, with ties settled by the tie-break learner."""
        return hard_vote(self.base_learner_predictions(X), self.tie_break_index_)

    def predict_proba(self, X: pd.DataFrame | NDArray[Any]) -> NDArray[Any]:
        """Return vote fractions of shape (n_samples, n_classes)."""
        return votes_to_proba(self.base_learner_predictions(X), self.classes_)
