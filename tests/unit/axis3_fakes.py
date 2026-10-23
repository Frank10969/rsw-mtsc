from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd


class FakeTrainableClassifier:
    def __init__(self, classes: list[int] | None = None) -> None:
        from lib.splits.axis3 import FOUR_CLASSES

        self.n_estimators = 1
        self.classes_ = np.arange(len(FOUR_CLASSES)) if classes is None else np.asarray(classes)
        self.inference_config_ = SimpleNamespace(MAX_NUMBER_OF_SAMPLES=1_000_000, SUBSAMPLE_SAMPLES=None)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> FakeTrainableClassifier:
        self.executor_ = SimpleNamespace(ensemble_members=[SimpleNamespace(X_train=np.zeros((len(X), 1)))])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        codes = np.arange(len(X)) % len(self.classes_)
        proba = np.full((len(X), len(self.classes_)), 0.01)
        proba[np.arange(len(X)), codes] = 1.0
        return proba / proba.sum(axis=1, keepdims=True)


def write_training_base_tree(
    out_dir: Path,
    predictions: pd.DataFrame,
    manifest: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    context: tuple[pd.DataFrame, np.ndarray] | None = None,
    predictions_train: pd.DataFrame | None = None,
) -> Path:
    from axes.axis3_heterogeneity.core.training_base_io import write_training_base_artifacts

    out_dir = Path(out_dir)
    stub = {"training_base": out_dir.name}
    write_training_base_artifacts(
        out_dir,
        predictions,
        stub if manifest is None else manifest,
        stub if metrics is None else metrics,
        context=context,
        predictions_train=predictions_train,
    )
    return out_dir
