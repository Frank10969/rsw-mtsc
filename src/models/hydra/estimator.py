"""Hydra estimator in the shared classifier interface."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.constants import RANDOM_STATE
from lib.estimators import BaseTSCEstimator
from lib.proba import scores_to_proba


class HydraEstimator(BaseTSCEstimator):
    """Hydra features with a ridge head that scales to large training sets.

    Parameters
    ----------
    n_kernels : int, default=None
        Kernels per group. None keeps the aeon default.
    n_groups : int, default=None
        Number of kernel groups. None keeps the aeon default.
    random_state : int, default=RANDOM_STATE
        Seed of the kernels and of the ridge hold-out split.
    n_jobs : int, default=1
        Parallel jobs of the transform.
    class_weight : {None, "balanced"}, default=None
        Row weighting of the ridge head. Other values raise ``ValueError`` in ``fit``.

    Attributes
    ----------
    classifier_ : HydraClassifierMonster
        Fitted transform and ridge head.

    References
    ----------
    Dempster, A., Schmidt, D. F., & Webb, G. I. (2023). Hydra: Competing convolutional kernels
    for fast and accurate time series classification. Data Mining and Knowledge Discovery.
    """

    def __init__(
        self,
        n_kernels: int | None = None,
        n_groups: int | None = None,
        random_state: int = RANDOM_STATE,
        n_jobs: int = 1,
        class_weight: str | None = None,
    ) -> None:
        self.n_kernels = n_kernels
        self.n_groups = n_groups
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.class_weight = class_weight

    @property
    def supports_sample_weight(self) -> bool:
        """Return False because the ridge head uses class weights only."""
        return False

    def fit_model(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None:
        """Fit the Hydra transform and ridge head on X of shape (n, n_channels, t)."""
        from models.hydra.gpu_hydra import HydraClassifierMonster

        self.classifier_ = HydraClassifierMonster(
            n_kernels=self.n_kernels,
            n_groups=self.n_groups,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            class_weight=self.class_weight,
        ).fit(np.asarray(X), np.asarray(y))

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return predicted labels of shape (n_samples,)."""
        return self.classifier_.predict(np.asarray(X))

    def predict_proba(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return softmax-normalized ridge scores of shape (n_samples, n_classes)."""
        proba = scores_to_proba(self.classifier_, np.asarray(X))
        assert proba is not None
        return proba
