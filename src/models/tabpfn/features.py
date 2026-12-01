"""Feature assembly, catch22 cache paths and numeric encoding for TabPFN."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lib.columns import ALWAYS_EXCLUDED_COLUMNS, CHANNEL_COLUMNS, TARGET_COLUMN, metadata_exclusions
from lib.feature_extraction import catch22_cache_dir, extract_catch22, load_feature_cache, save_feature_cache
from lib.logging_setup import get_logger
from lib.metadata_features import is_metadata_column

logger = get_logger(__name__)

CATCH22_TRAIN_CACHE_TEMPLATE = "catch22_n{size}.npz"
CATCH22_TEST_CACHE_FILE = "catch22_test.npz"

CatchExtractor = Callable[..., tuple[NDArray[Any], list[str]]]


def get_metadata_features_for_tabpfn(
    df: pd.DataFrame,
    target_column: str,
    channel_columns: list[str],
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Return the metadata columns of df with string columns cast to category.

    Parameters
    ----------
    df : DataFrame
        Input rows.
    target_column : str
        Label column, excluded.
    channel_columns : list of str
        Time-series columns, excluded.
    config : dict, default=None
        Optional keys ``EXCLUDE_METADATA_COLUMNS`` and ``EXCLUDE_COLUMN_KEYWORDS``. None loads the
        default exclusions. An empty dict adds no exclusions.

    Returns
    -------
    DataFrame
        Copy of the selected metadata columns.
    """
    exclude_columns = set(ALWAYS_EXCLUDED_COLUMNS) | {target_column}
    exclude_keywords: list[str] = []

    if config is None:
        config = metadata_exclusions()
    if config:
        if "EXCLUDE_METADATA_COLUMNS" in config:
            exclude_columns |= set(config["EXCLUDE_METADATA_COLUMNS"])
        if "EXCLUDE_COLUMN_KEYWORDS" in config:
            exclude_keywords = list(config["EXCLUDE_COLUMN_KEYWORDS"])

    exclude_columns.update(channel_columns)

    metadata_cols = [
        column for column in df.columns if is_metadata_column(column, df, exclude_columns, exclude_keywords)
    ]
    df_meta = df[metadata_cols].copy()

    cat_cols = df_meta.select_dtypes(include=["object", "category"]).columns
    for column in cat_cols:
        df_meta[column] = df_meta[column].astype("category")

    return df_meta


def catch22_train_cache_path(data_dir: str | Path, train_size: int) -> Path:
    """Return the catch22 cache path of a training subsample."""
    return catch22_cache_dir(data_dir) / CATCH22_TRAIN_CACHE_TEMPLATE.format(size=train_size)


def catch22_test_cache_path(data_dir: str | Path) -> Path:
    """Return the catch22 cache path of the test split."""
    return catch22_cache_dir(data_dir) / CATCH22_TEST_CACHE_FILE


def get_or_extract_catch22(
    X: NDArray[Any],
    cache_path: str | Path,
    channel_names: list[str],
    progress_desc: str = "Catch22",
    extractor: CatchExtractor = extract_catch22,
) -> tuple[NDArray[Any], list[str]]:
    """Load catch22 features from the cache, or extract and cache them.

    Parameters
    ----------
    X : ndarray of shape (n_cases, n_channels, n_timepoints)
        Cases.
    cache_path : str or Path
        Cache archive. A cache whose row count differs from ``len(X)`` is rebuilt.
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
        features, names, _ = load_feature_cache(cache_path)
        if len(features) == len(X):
            logger.info("Catch22 cache hit: %s", cache_path)
            return features, names
        logger.warning("Catch22 cache %s: %d rows, %d cases, re-extract", cache_path, len(features), len(X))
    features, names = extractor(X, channel_names=channel_names, progress_desc=progress_desc)
    save_feature_cache(cache_path, features, names)
    return features, names


def combine_features(catch22: NDArray[Any], catch22_names: list[str], meta_rows: pd.DataFrame) -> pd.DataFrame:
    """Append the TabPFN metadata features to the catch22 columns."""
    meta = get_metadata_features_for_tabpfn(meta_rows, TARGET_COLUMN, CHANNEL_COLUMNS, metadata_exclusions(axis2=True))
    return pd.concat([pd.DataFrame(catch22, columns=catch22_names), meta.reset_index(drop=True)], axis=1)


def category_levels(features: pd.DataFrame) -> dict[str, list[Any]]:
    """Return the category levels of each categorical column."""
    return {
        str(column): list(series.cat.categories)
        for column, series in features.select_dtypes(include="category").items()
    }


def to_tabpfn_numeric(features: pd.DataFrame, levels: dict[str, list[Any]]) -> pd.DataFrame:
    """Encode categoricals as float codes and nullable dtypes as float64.

    ``levels`` come from training. Levels unseen there become NaN.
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
