"""Abstract scikit-learn compatible base class for time series classifiers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from lib.logging_setup import get_logger

logger = get_logger(__name__)


class BaseTSCEstimator(ClassifierMixin, BaseEstimator, ABC):  # type: ignore[misc]
    """Base class for classifiers with a scikit-learn interface.

    Subclasses implement ``fit_model`` and ``predict_proba``. ``fit`` records the
    classes and drops ``sample_weight`` with a warning when the subclass does not
    support it.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted unique labels seen in ``fit``.
    n_classes_ : int
        Number of classes.
    is_fitted_ : bool
        True after ``fit`` has run.
    """

    classes_: NDArray[Any]
    n_classes_: int
    is_fitted_: bool

    @property
    def supports_sample_weight(self) -> bool:
        """Return True if ``fit_model`` uses ``sample_weight``, False by default."""
        return False

    def prepare_features(self, X: NDArray[Any]) -> Any:
        """Convert the input into the form the wrapped model expects.

        The default returns ``np.asarray(X)``.
        """
        return np.asarray(X)

    def fit(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None = None) -> BaseTSCEstimator:
        """Fit the classifier.

        Parameters
        ----------
        X : array-like
            Training input, of shape (n_samples, n_channels, n_timepoints) for time
            series models. Passed through ``prepare_features``.
        y : ndarray of shape (n_samples,)
            Class labels.
        sample_weight : ndarray of shape (n_samples,), default=None
            Per-sample weights. Ignored with a warning if unsupported.

        Returns
        -------
        self : BaseTSCEstimator
        """
        X = self.prepare_features(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        if sample_weight is not None and not self.supports_sample_weight:
            logger.warning("%s ignores sample_weight (unsupported by the wrapped model).", type(self).__name__)
            sample_weight = None
        self.fit_model(X, y, sample_weight)
        self.is_fitted_ = True
        return self

    @abstractmethod
    def fit_model(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None:
        """Fit the wrapped model on prepared features."""
        ...

    @abstractmethod
    def predict_proba(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return class probabilities of shape (n_samples, n_classes)."""
        ...

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return the class with the highest predicted probability."""
        proba = self.predict_proba(X)
        return cast("NDArray[Any]", self.classes_[np.argmax(proba, axis=1)])

    def save(self, path: str | Path) -> None:
        """Pickle the estimator to ``path`` with joblib, creating parent directories."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> BaseTSCEstimator:
        """Load an estimator written by ``save``."""
        return cast("BaseTSCEstimator", joblib.load(Path(path)))
