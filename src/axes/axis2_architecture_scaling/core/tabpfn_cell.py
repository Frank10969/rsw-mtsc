"""TabPFN in-context cell on catch22 features and metadata."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from axes.axis2_architecture_scaling.core.cell_layout import load_test_meta_rows, load_train_meta_rows
from lib.columns import CHANNEL_COLUMNS
from lib.feature_extraction import extract_catch22
from models.tabpfn.features import CATCH22_TEST_CACHE_FILE as CATCH22_TEST_CACHE_FILE
from models.tabpfn.features import CATCH22_TRAIN_CACHE_TEMPLATE as CATCH22_TRAIN_CACHE_TEMPLATE
from models.tabpfn.features import CatchExtractor as CatchExtractor
from models.tabpfn.features import catch22_test_cache_path as catch22_test_cache_path
from models.tabpfn.features import catch22_train_cache_path as catch22_train_cache_path
from models.tabpfn.features import category_levels as category_levels
from models.tabpfn.features import combine_features as combine_features
from models.tabpfn.features import get_or_extract_catch22 as get_or_extract_catch22
from models.tabpfn.features import to_tabpfn_numeric as to_tabpfn_numeric
from models.tabpfn.models import TABPFN_ICL_ARTIFACT_FILE as TABPFN_ICL_ARTIFACT_FILE
from models.tabpfn.models import TABPFN_ICL_FIT_MODE as TABPFN_ICL_FIT_MODE

if TYPE_CHECKING:
    from axes.axis2_architecture_scaling.core.cell_context import CellContext


def build_train_features(
    X: np.ndarray, context: CellContext, extractor: CatchExtractor = extract_catch22
) -> pd.DataFrame:
    """Build catch22 and metadata features of the training subsample."""
    cache_path = catch22_train_cache_path(context.data_dir, context.train_size)
    catch22, names = get_or_extract_catch22(X, cache_path, CHANNEL_COLUMNS, "Catch22 train", extractor)
    meta_rows = load_train_meta_rows(context.split_dir, context.local_indices)
    return combine_features(catch22, names, meta_rows)


def build_test_features(
    X: np.ndarray, context: CellContext, extractor: CatchExtractor = extract_catch22
) -> pd.DataFrame:
    """Build catch22 and metadata features of the test split."""
    cache_path = catch22_test_cache_path(context.data_dir)
    catch22, names = get_or_extract_catch22(X, cache_path, CHANNEL_COLUMNS, "Catch22 test", extractor)
    meta_rows = load_test_meta_rows(context.split_dir)
    return combine_features(catch22, names, meta_rows)


class TabPFNCellEstimator:
    """TabPFN classifier that takes case tensors and builds its own features.

    Parameters
    ----------
    inner : object
        TabPFN classifier.
    context : CellContext
        Supplies the cache root and the metadata.
    extractor : callable, default=extract_catch22
        catch22 feature extractor.

    Attributes
    ----------
    category_levels_ : dict of str to list
        Category levels learned in ``fit``.
    n_features_in_ : int
        Number of training features.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Training feature names.
    """

    def __init__(self, inner: Any, context: CellContext, extractor: CatchExtractor = extract_catch22) -> None:
        self.inner = inner
        self.context = context
        self.extractor = extractor
        self.fit_X: np.ndarray | None = None
        self.fit_features: pd.DataFrame | None = None
        self.fit_y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> TabPFNCellEstimator:
        """Build the training features and fit them as the in-context set."""
        features = build_train_features(X, self.context, self.extractor)
        self.category_levels_ = category_levels(features)
        features = to_tabpfn_numeric(features, self.category_levels_)
        self.inner.fit(features, y)
        self.fit_X = X
        self.fit_features = features
        self.fit_y = np.asarray(y)
        self.n_features_in_ = features.shape[1]
        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels for ``X``."""
        return self.inner.predict(self.features_for(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities for ``X``."""
        return self.inner.predict_proba(self.features_for(X))

    def features_for(self, X: np.ndarray) -> pd.DataFrame:
        """Return the features of ``X``.

        The training tensor itself returns the cached training features. Any other ``X`` must be the test split.
        """
        if X is self.fit_X:
            return self.fit_features
        return to_tabpfn_numeric(build_test_features(X, self.context, self.extractor), self.category_levels_)

    def persist_cell_model(self, out_dir: str | Path) -> str:
        """Save the in-context training set and return the file name."""
        out_dir = Path(out_dir)
        if self.fit_features is None:
            raise RuntimeError("tabpfn_icl: not fitted")
        path = out_dir / TABPFN_ICL_ARTIFACT_FILE
        np.savez_compressed(
            path,
            X=self.fit_features.to_numpy(),
            y=self.fit_y,
            columns=np.array(self.fit_features.columns, dtype=object),
        )
        return TABPFN_ICL_ARTIFACT_FILE


def build_tabpfn_icl(seed: int, train_size: int, context: CellContext) -> TabPFNCellEstimator:
    """Build the class-balanced TabPFN cell estimator."""
    from models.tabpfn.models import build_tabpfn_classifier

    inner = build_tabpfn_classifier(random_state=seed, balance_probabilities=True)
    inner.set_params(ignore_pretraining_limits=True, fit_mode=TABPFN_ICL_FIT_MODE)
    return TabPFNCellEstimator(inner, context)
