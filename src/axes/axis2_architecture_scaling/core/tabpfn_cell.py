from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN, metadata_exclusions
from lib.feature_extraction import extract_catch22
from lib.logging_setup import get_logger
from lib.splits.split_bundle import SPLIT_TEST_META_FILE, SPLIT_TRAIN_META_FILE
from models.tabpfn.features import get_metadata_features_for_tabpfn

if TYPE_CHECKING:
    from axes.axis2_architecture_scaling.core.cell_context import CellContext

logger = get_logger(__name__)

FEATURES_SUBDIR = "features"
CATCH22_TRAIN_CACHE_TEMPLATE = "catch22_n{size}.npz"
CATCH22_TEST_CACHE_FILE = "catch22_test.npz"
CATCH22_VAL_CACHE_FILE = "catch22_val.npz"


TABPFN_ICL_FIT_MODE = "fit_with_cache"

TABPFN_ICL_ARTIFACT_FILE = "tabpfn_icl_context.npz"

CatchExtractor = Callable[..., tuple[np.ndarray, list[str]]]


def catch22_cache_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / FEATURES_SUBDIR


def catch22_train_cache_path(data_dir: str | Path, train_size: int) -> Path:
    return catch22_cache_dir(data_dir) / CATCH22_TRAIN_CACHE_TEMPLATE.format(size=train_size)


def catch22_test_cache_path(data_dir: str | Path) -> Path:
    return catch22_cache_dir(data_dir) / CATCH22_TEST_CACHE_FILE


def catch22_val_cache_path(data_dir: str | Path) -> Path:
    return catch22_cache_dir(data_dir) / CATCH22_VAL_CACHE_FILE


def get_or_extract_catch22(
    X: np.ndarray,
    cache_path: str | Path,
    channel_names: list[str],
    progress_desc: str = "Catch22",
    extractor: CatchExtractor = extract_catch22,
) -> tuple[np.ndarray, list[str]]:
    cache_path = Path(cache_path)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as cached:
            features, names = cached["features"], list(cached["feature_names"])
        if len(features) == len(X):
            logger.info("Catch22 cache hit: %s", cache_path)
            return features, names
        logger.warning("Catch22 cache %s holds %d rows for %d cases; re-extracting", cache_path, len(features), len(X))
    features, names = extractor(X, channel_names=channel_names, progress_desc=progress_desc)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=features, feature_names=np.array(names, dtype=object))
    logger.info("Catch22 cache written: %s (%d samples)", cache_path, len(features))
    return features, names


def load_train_meta_rows(split_dir: str | Path, local_indices: np.ndarray) -> pd.DataFrame:
    meta_train = pd.read_parquet(Path(split_dir) / SPLIT_TRAIN_META_FILE)
    return meta_train.iloc[local_indices].reset_index(drop=True)


def load_test_meta_rows(split_dir: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(split_dir) / SPLIT_TEST_META_FILE)


def combine_features(catch22: np.ndarray, catch22_names: list[str], meta_rows: pd.DataFrame) -> pd.DataFrame:
    meta = get_metadata_features_for_tabpfn(meta_rows, TARGET_COLUMN, CHANNEL_COLUMNS, metadata_exclusions(axis2=True))
    return pd.concat([pd.DataFrame(catch22, columns=catch22_names), meta.reset_index(drop=True)], axis=1)


def category_levels(features: pd.DataFrame) -> dict[str, list]:
    return {col: list(series.cat.categories) for col, series in features.select_dtypes(include="category").items()}


def to_tabpfn_numeric(features: pd.DataFrame, levels: dict[str, list]) -> pd.DataFrame:
    out = features.copy()
    for col, lv in levels.items():
        codes = pd.Categorical(out[col], categories=lv).codes.astype("float32")
        codes[codes == -1] = np.nan
        out[col] = codes
    for col in out.columns:
        dtype = out[col].dtype
        if isinstance(dtype, pd.api.extensions.ExtensionDtype) and not isinstance(dtype, pd.CategoricalDtype):
            out[col] = out[col].astype("float64")
    return out


def build_train_features(
    X: np.ndarray, context: CellContext, extractor: CatchExtractor = extract_catch22
) -> pd.DataFrame:
    cache_path = catch22_train_cache_path(context.data_dir, context.train_size)
    catch22, names = get_or_extract_catch22(X, cache_path, CHANNEL_COLUMNS, "Catch22 train", extractor)
    meta_rows = load_train_meta_rows(context.split_dir, context.local_indices)
    return combine_features(catch22, names, meta_rows)


def build_test_features(
    X: np.ndarray, context: CellContext, extractor: CatchExtractor = extract_catch22
) -> pd.DataFrame:
    cache_path = catch22_test_cache_path(context.data_dir)
    catch22, names = get_or_extract_catch22(X, cache_path, CHANNEL_COLUMNS, "Catch22 test", extractor)
    meta_rows = load_test_meta_rows(context.split_dir)
    return combine_features(catch22, names, meta_rows)


def build_val_features(
    X_val: np.ndarray, context: CellContext, val_local_indices: np.ndarray, extractor: CatchExtractor = extract_catch22
) -> pd.DataFrame:
    cache_path = catch22_val_cache_path(context.data_dir)
    catch22, names = get_or_extract_catch22(X_val, cache_path, CHANNEL_COLUMNS, "Catch22 val", extractor)
    return combine_features(catch22, names, load_train_meta_rows(context.split_dir, val_local_indices))


class TabPFNCellEstimator:
    def __init__(self, inner: Any, context: CellContext, extractor: CatchExtractor = extract_catch22) -> None:
        self.inner = inner
        self.context = context
        self.extractor = extractor
        self.fit_X: np.ndarray | None = None
        self.fit_features: pd.DataFrame | None = None
        self.fit_y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> TabPFNCellEstimator:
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
        return self.inner.predict(self.features_for(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.inner.predict_proba(self.features_for(X))

    def predict_proba_val(self, X_val: np.ndarray, val_local_indices: np.ndarray) -> np.ndarray:
        features = build_val_features(X_val, self.context, val_local_indices, self.extractor)
        return self.inner.predict_proba(to_tabpfn_numeric(features, self.category_levels_))

    def features_for(self, X: np.ndarray) -> pd.DataFrame:
        if X is self.fit_X:
            return self.fit_features
        return to_tabpfn_numeric(build_test_features(X, self.context, self.extractor), self.category_levels_)

    def persist_cell_model(self, out_dir: str | Path) -> str:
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
    from models.tabpfn.models import build_tabpfn_classifier

    inner = build_tabpfn_classifier(random_state=seed, balance_probabilities=True)
    inner.set_params(ignore_pretraining_limits=True, fit_mode=TABPFN_ICL_FIT_MODE)
    return TabPFNCellEstimator(inner, context)
