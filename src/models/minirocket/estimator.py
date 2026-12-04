"""MiniRocket transform with a cross-validated ridge classifier."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.constants import RANDOM_STATE
from lib.estimators import BaseTSCEstimator
from lib.proba import scores_to_proba

MINI_DEFAULT_N_KERNELS = 10000
RIDGE_ALPHAS = np.logspace(-3, 3, 10)


class MiniRocketEstimator(BaseTSCEstimator):
    """MiniRocket features with a ridge classifier tuned by leave-one-out CV.

    Parameters
    ----------
    n_kernels : int, default=MINI_DEFAULT_N_KERNELS
        Number of convolution kernels.
    random_state : int, default=RANDOM_STATE
        Seed of the transform.
    n_jobs : int, default=1
        Parallel jobs of the transform.
    use_scaler : bool, default=True
        Scale features to unit variance, without centering, before the ridge fit.
    class_weight : {"balanced"}, dict or None, default="balanced"
        Class weights of ``RidgeClassifierCV``.

    Attributes
    ----------
    transformer_ : MiniRocket
        Fitted transform.
    scaler_ : StandardScaler or None
        Fitted scaler, None if ``use_scaler`` is False.
    classifier_ : RidgeClassifierCV
        Ridge classifier with the penalty chosen from ``RIDGE_ALPHAS``.

    References
    ----------
    Dempster, A., Schmidt, D. F., & Webb, G. I. (2021). MiniRocket: A very fast (almost)
    deterministic transform for time series classification. KDD.
    """

    def __init__(
        self,
        n_kernels: int = MINI_DEFAULT_N_KERNELS,
        random_state: int = RANDOM_STATE,
        n_jobs: int = 1,
        use_scaler: bool = True,
        class_weight: str | dict[str, float] | None = "balanced",
    ) -> None:
        self.n_kernels = n_kernels
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.use_scaler = use_scaler
        self.class_weight = class_weight

    @property
    def supports_sample_weight(self) -> bool:
        """Return False because the ridge fit ignores sample weights."""
        return False

    def fit_model(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None:
        """Fit transform, optional scaler and ridge classifier."""
        from aeon.transformations.collection.convolution_based import MiniRocket
        from sklearn.linear_model import RidgeClassifierCV
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X)
        self.transformer_ = MiniRocket(n_kernels=self.n_kernels, random_state=self.random_state, n_jobs=self.n_jobs)
        features = self.transformer_.fit(X).transform(X)
        self.scaler_ = StandardScaler(with_mean=False) if self.use_scaler else None
        if self.scaler_ is not None:
            features = self.scaler_.fit_transform(features)
        self.classifier_ = RidgeClassifierCV(alphas=RIDGE_ALPHAS, class_weight=self.class_weight).fit(
            features, np.asarray(y)
        )

    def transform_features(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return MiniRocket features of X, scaled if a scaler was fitted."""
        transformed = self.transformer_.transform(np.asarray(X))
        if self.scaler_ is not None:
            transformed = self.scaler_.transform(transformed)
        return np.asarray(transformed)

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return predicted labels of shape (n_samples,)."""
        return np.asarray(self.classifier_.predict(self.transform_features(X)))

    def predict_proba(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return softmax-normalized ridge scores of shape (n_samples, n_classes)."""
        proba = scores_to_proba(self.classifier_, self.transform_features(X))
        assert proba is not None
        return proba
