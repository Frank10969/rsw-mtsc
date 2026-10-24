"""TabPFN in-context cell on catch22 features and metadata."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from axes.axis2_architecture_scaling.core.cell_layout import load_test_meta_rows, load_train_meta_rows
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN, metadata_exclusions
from lib.feature_extraction import catch22_cache_dir, extract_catch22
from lib.logging_setup import get_logger
from models.tabpfn.features import get_metadata_features_for_tabpfn

if TYPE_CHECKING:
    from axes.axis2_architecture_scaling.core.cell_context import CellContext

logger = get_logger(__name__)

CATCH22_TRAIN_CACHE_TEMPLATE = "catch22_n{size}.npz"
CATCH22_TEST_CACHE_FILE = "catch22_test.npz"


TABPFN_ICL_FIT_MODE = "fit_with_cache"

TABPFN_ICL_ARTIFACT_FILE = "tabpfn_icl_context.npz"

CatchExtractor = Callable[..., tuple[np.ndarray, list[str]]]


def catch22_train_cache_path(data_dir: str | Path, train_size: int) -> Path:
    """Return the catch22 cache path of a training subsample."""
    return catch22_cache_dir(data_dir) / CATCH22_TRAIN_CACHE_TEMPLATE.format(size=train_size)


def catch22_test_cache_path(data_dir: str | Path) -> Path:
    """Return the catch22 cache path of the test split."""
    return catch22_cache_dir(data_dir) / CATCH22_TEST_CACHE_FILE


def get_or_extract_catch22(
    X: np.ndarray,
    cache_path: str | Path,
    channel_names: list[str],
    progress_desc: str = "Catch22",
    extractor: CatchExtractor = extract_catch22,
) -> tuple[np.ndarray, list[str]]:
    """Load catch22 features from the cache, or extract and cache them.

    Parameters
    ----------
    X : ndarray of shape (n_cases, n_channels, n_timepoints)
        Cases.
    cache_path : str or Path
        Cache archive; a cache whose row count differs from ``len(X)`` is rebuilt.
    channel_names : list of str
        Channel names used in the feature names.
    progress_desc : str, default="Catch22"
        Progress bar label.
    extractor : callable, default=extract_catch22
        Returns ``(features, feature_names)``.

    Returns
    -------
    features : ndarray of shape (n_cases, n_features)
        catch22 features.
    names : list of str
        Feature names.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as cached:
            features, names = cached["features"], list(cached["feature_names"])
        if len(features) == len(X):
            logger.info("Catch22 cache hit: %s", cache_path)
            return features, names
        logger.warning("Catch22 cache %s: %d rows, %d cases, re-extract", cache_path, len(features), len(X))
    features, names = extractor(X, channel_names=channel_names, progress_desc=progress_desc)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=features, feature_names=np.array(names, dtype=object))
    logger.info("Catch22 cache written: %s (%d samples)", cache_path, len(features))
    return features, names


def combine_features(catch22: np.ndarray, catch22_names: list[str], meta_rows: pd.DataFrame) -> pd.DataFrame:
    """Append the TabPFN metadata features to the catch22 columns."""
    meta = get_metadata_features_for_tabpfn(meta_rows, TARGET_COLUMN, CHANNEL_COLUMNS, metadata_exclusions(axis2=True))
    return pd.concat([pd.DataFrame(catch22, columns=catch22_names), meta.reset_index(drop=True)], axis=1)


def category_levels(features: pd.DataFrame) -> dict[str, list]:
    """Return the category levels of each categorical column."""
    return {
        column: list(series.cat.categories) for column, series in features.select_dtypes(include="category").items()
    }


def to_tabpfn_numeric(features: pd.DataFrame, levels: dict[str, list]) -> pd.DataFrame:
    """Encode categoricals as float codes and nullable dtypes as float64.

    ``levels`` come from training; levels unseen there become NaN.
    """
    out = features.copy()
    for column, categories in levels.items():
        codes = pd.Categorical(out[column], categories=categories).codes.astype("float32")
        # Levels unseen in training map to NaN.
        codes[codes == -1] = np.nan
        out[column] = codes
    for column in out.columns:
        dtype = out[column].dtype
        if isinstance(dtype, pd.api.extensions.ExtensionDtype) and not isinstance(dtype, pd.CategoricalDtype):
            out[column] = out[column].astype("float64")
    return out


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

        The training tensor itself returns the cached training features; any other ``X`` must be the test split.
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
