from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lib.constants import DEFECT_CLASS_COLUMN
from lib.data_loading import get_channel_columns
from lib.metadata_features import fit_metadata_features, transform_metadata_features
from lib.tensors import convert_to_3d_array


class KnownTensorViews:
    def __init__(self) -> None:
        self.entries: list[tuple[Any, np.ndarray]] = []

    def register(self, view: pd.DataFrame, tensor: np.ndarray) -> None:
        self.entries.append((view, tensor))

    def get(self, view: pd.DataFrame) -> np.ndarray | None:
        for known_view, tensor in self.entries:
            if view is known_view:
                return tensor
        return None

    def clear(self) -> None:
        self.entries.clear()


class ChannelViewEstimator:
    def __init__(
        self,
        inner,
        channel_columns: list[str] | None = None,
        norm_type: str | None = None,
        known_tensors: KnownTensorViews | None = None,
    ):
        self.inner = inner
        self.channel_columns = channel_columns
        self.norm_type = norm_type
        self.known_tensors = known_tensors

    def as_tensor(self, X: pd.DataFrame) -> np.ndarray:
        if self.known_tensors is not None and self.norm_type is None:
            known = self.known_tensors.get(X)
            if known is not None:
                return known
        return convert_to_3d_array(X, self.channel_columns_, norm_type=self.norm_type)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> ChannelViewEstimator:
        self.channel_columns_ = self.channel_columns or get_channel_columns(X)
        self.inner.fit(self.as_tensor(X), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.inner.predict(self.as_tensor(X))


class MetadataViewEstimator:
    def __init__(
        self,
        inner,
        target_column: str = DEFECT_CLASS_COLUMN,
        channel_columns: list[str] | None = None,
        config: dict | None = None,
        native_category_columns: list[str] | None = None,
    ):
        self.inner = inner
        self.target_column = target_column
        self.channel_columns = channel_columns
        self.config = config
        self.native_category_columns = native_category_columns

    def as_matrix(self, df_meta: pd.DataFrame):
        if df_meta.select_dtypes(include=["category"]).columns.empty:
            return df_meta.to_numpy()
        return df_meta

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> MetadataViewEstimator:
        channel_columns = self.channel_columns or get_channel_columns(X)
        df_meta, fit_state = fit_metadata_features(
            X, self.target_column, channel_columns, self.config, self.native_category_columns
        )
        self.fit_state_ = fit_state
        self.inner.fit(self.as_matrix(df_meta), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        df_meta = transform_metadata_features(X, self.fit_state_)
        return self.inner.predict(self.as_matrix(df_meta))
