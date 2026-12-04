"""Default-parameter XGBoost cell estimator on TabPFN tabular features."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.cell_layout import MODEL_FILE
from axes.axis2_architecture_scaling.core.model_groups import XGBOOST_MODELS as XGBOOST_MODELS
from axes.axis2_architecture_scaling.core.tabpfn_cell import CatchExtractor, TabPFNCellEstimator
from lib.feature_extraction import extract_catch22
from models.xgboost_meta.estimator import resolve_xgb_params

XGB_CELL_N_JOBS = -1


class XGBoostCellClassifier:
    """Default-parameter XGBoost classifier behind the TabPFN inner interface.

    Parameters
    ----------
    seed : int
        Random seed.
    balanced : bool
        If True, fit with inverse-frequency sample weights.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted unique class labels observed during ``fit``.
    model_ : xgboost.XGBClassifier
        Fitted XGBoost booster instance.
    """

    def __init__(self, seed: int, balanced: bool) -> None:
        self.seed = seed
        self.balanced = balanced

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray) -> XGBoostCellClassifier:
        """Fit default XGBoost on labels mapped to ``0..k-1``."""
        import xgboost as xgb

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        params = resolve_xgb_params({"n_jobs": XGB_CELL_N_JOBS, "device": "cpu"}, len(self.classes_), self.seed)
        weights = compute_sample_weight("balanced", y) if self.balanced else None
        self.model_ = xgb.XGBClassifier(**params).fit(X, np.searchsorted(self.classes_, y), sample_weight=weights)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return class probabilities, one column per entry of ``classes_``."""
        return np.asarray(self.model_.predict_proba(X))

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return predicted class labels in ``classes_`` order."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class XGBoostCellEstimator(TabPFNCellEstimator):
    """TabPFN feature path around a default XGBoost classifier."""

    def persist_cell_model(self, out_dir: str | Path) -> str:
        """Save the inner XGBoost classifier with joblib and return the file name."""
        joblib.dump(self.inner, Path(out_dir) / MODEL_FILE)
        return MODEL_FILE


def build_xgboost_cell(
    seed: int,
    context: CellContext,
    balanced: bool,
    extractor: CatchExtractor = extract_catch22,
) -> XGBoostCellEstimator:
    """Build an XGBoost cell estimator on the TabPFN features."""
    return XGBoostCellEstimator(XGBoostCellClassifier(seed, balanced), context, extractor)


def xgboost_builder(balanced: bool) -> Callable[..., Any]:
    """Return a ``MODEL_BUILDERS`` factory for one XGBoost line."""

    def build(seed: int, train_size: int, context: CellContext) -> XGBoostCellEstimator:
        return build_xgboost_cell(seed, context, balanced)

    return build
