from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.constants import RANDOM_STATE
from lib.estimators import BaseTSCEstimator
from lib.proba import scores_to_proba


class HydraEstimator(BaseTSCEstimator):
    def __init__(
        self,
        n_kernels: int | None = None,
        n_groups: int | None = None,
        random_state: int = RANDOM_STATE,
        n_jobs: int = 1,
        class_weight: str | dict[str, float] | None = None,
    ) -> None:
        self.n_kernels = n_kernels
        self.n_groups = n_groups
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.class_weight = class_weight

    @property
    def supports_sample_weight(self) -> bool:
        return False

    def fit_model(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None:
        from models.hydra.gpu_hydra import HydraClassifierMonster

        self.classifier_ = HydraClassifierMonster(
            n_kernels=self.n_kernels,
            n_groups=self.n_groups,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            class_weight=self.class_weight,
        ).fit(np.asarray(X), np.asarray(y))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classifier_.predict(np.asarray(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return scores_to_proba(self.classifier_, np.asarray(X))
