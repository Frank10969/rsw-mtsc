"""XGBoost classifier on tabular metadata features."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.constants import RANDOM_STATE
from lib.estimators import BaseTSCEstimator


def resolve_xgb_params(
    xgb_params: dict[str, Any],
    n_classes: int,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Fill in objective, evaluation metric, seed and class count.

    Parameters
    ----------
    xgb_params : dict
        XGBoost parameters. Not modified.
    n_classes : int
        Number of classes. Above two selects the multiclass objective and metric.
    random_state : int, default=RANDOM_STATE
        Seed used if ``xgb_params`` has no ``random_state``.

    Returns
    -------
    dict
        Copy with missing keys added. ``num_class`` is always set for multiclass.
    """
    params = dict(xgb_params)
    if "objective" not in params:
        params["objective"] = "multi:softprob" if n_classes > 2 else "binary:logistic"
    if "eval_metric" not in params:
        params["eval_metric"] = "mlogloss" if n_classes > 2 else "logloss"
    if "random_state" not in params:
        params["random_state"] = random_state
    if n_classes > 2:
        params["num_class"] = n_classes
    return params


class XGBoostMetaEstimator(BaseTSCEstimator):
    """XGBoost classifier on metadata, with native categorical support.

    Parameters
    ----------
    xgb_params : dict
        Arguments of ``XGBClassifier``. Missing defaults come from ``resolve_xgb_params``.
    random_state : int, default=RANDOM_STATE
        Seed used if ``xgb_params`` has none.
    use_scaler : bool, default=True
        Standardise numeric input. Ignored for DataFrames with category columns.

    Attributes
    ----------
    classifier_ : XGBClassifier
        Fitted model on label indices into ``classes_``.
    scaler_ : StandardScaler or None
        Fitted scaler, None without scaling.
    categorical_ : bool
        True if the model was fitted on a DataFrame with category columns.
    """

    def __init__(
        self,
        xgb_params: dict[str, Any],
        random_state: int = RANDOM_STATE,
        use_scaler: bool = True,
    ) -> None:
        self.xgb_params = xgb_params
        self.random_state = random_state
        self.use_scaler = use_scaler

    @property
    def supports_sample_weight(self) -> bool:
        """Return True because sample weights are passed to XGBoost."""
        return True

    @staticmethod
    def has_categoricals(X: Any) -> bool:
        """Return True if X is a DataFrame with at least one category column."""
        import pandas as pd

        return isinstance(X, pd.DataFrame) and not X.select_dtypes(include=["category"]).columns.empty

    def prepare_features(self, X: NDArray[Any]) -> Any:
        """Keep DataFrames with category columns and convert other input to an ndarray."""
        return X if self.has_categoricals(X) else np.asarray(X)

    def fit_model(self, X: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None) -> None:
        """Fit the optional scaler and the XGBoost model."""
        import xgboost as xgb
        from sklearn.preprocessing import StandardScaler

        self.categorical_ = self.has_categoricals(X)
        # XGBoost expects labels 0 .. n_classes - 1.
        y_idx = np.searchsorted(self.classes_, y)
        params = resolve_xgb_params(self.xgb_params, self.n_classes_, self.random_state)

        if self.categorical_:
            self.scaler_ = None
            params["enable_categorical"] = True
            X_fit: Any = X
        else:
            X = np.asarray(X, dtype=float)
            self.scaler_ = StandardScaler().fit(X) if self.use_scaler else None
            X_fit = self.scaler_.transform(X) if self.scaler_ is not None else X

        model = xgb.XGBClassifier(**params)
        model.fit(X_fit, y_idx, sample_weight=sample_weight)
        self.classifier_ = model

    def transform_features(self, X: NDArray[Any]) -> Any:
        """Apply the fitted scaler unless the model uses native categoricals."""
        if getattr(self, "categorical_", False):
            return X
        X = np.asarray(X, dtype=float)
        return np.asarray(self.scaler_.transform(X)) if self.scaler_ is not None else X

    def predict_proba(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return class probabilities of shape (n_samples, n_classes)."""
        return np.asarray(self.classifier_.predict_proba(self.transform_features(X)))
