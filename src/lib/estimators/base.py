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
    classes_: NDArray[Any]
    n_classes_: int
    is_fitted_: bool

    @property
    def supports_sample_weight(self) -> bool:
        return False

    def prepare_features(self, X: NDArray[Any]) -> Any:
        return np.asarray(X)

    def fit(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None = None) -> BaseTSCEstimator:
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
    def fit_model(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None: ...

    @abstractmethod
    def predict_proba(self, X: NDArray[Any]) -> NDArray[Any]: ...

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        proba = self.predict_proba(X)
        return cast("NDArray[Any]", self.classes_[np.argmax(proba, axis=1)])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> BaseTSCEstimator:
        return cast("BaseTSCEstimator", joblib.load(Path(path)))
