"""Wrappers that feed a channel tensor or metadata view to an estimator."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd
from numpy.typing import NDArray

from lib.constants import DEFECT_CLASS_COLUMN
from lib.data_loading import get_channel_columns
from lib.metadata_features import fit_metadata_features, transform_metadata_features
from lib.tensors import convert_to_3d_array


class KnownTensorViews:
    """Cache of precomputed tensors keyed by DataFrame identity.

    Notes
    -----
    Lookup compares with ``is``, so only the registered object hits, not an equal copy.
    """

    def __init__(self) -> None:
        self.entries: list[tuple[Any, NDArray[Any]]] = []

    def register(self, view: pd.DataFrame, tensor: NDArray[Any]) -> None:
        """Store the tensor computed for this DataFrame object."""
        self.entries.append((view, tensor))

    def get(self, view: pd.DataFrame) -> NDArray[Any] | None:
        """Return the tensor registered for this exact object, or None."""
        for known_view, tensor in self.entries:
            if view is known_view:
                return tensor
        return None

    def clear(self) -> None:
        """Drop all registered tensors."""
        self.entries.clear()


class ChannelViewEstimator:
    """Fit an inner estimator on the channel tensor of a DataFrame.

    Parameters
    ----------
    inner : estimator
        Model with ``fit`` and ``predict`` on ndarray of shape (n_samples, n_channels, n_timepoints).
    channel_columns : list of str, default=None
        Channel columns to stack. None means the channel columns detected in ``fit``.
    norm_type : str, default=None
        Per-series normalization passed to ``convert_to_3d_array``. None leaves series unchanged.
    known_tensors : KnownTensorViews, default=None
        Precomputed tensors to reuse instead of converting the DataFrame again.

    Attributes
    ----------
    channel_columns_ : list of str
        Channel columns used in ``fit`` and ``predict``.
    """

    def __init__(
        self,
        inner: Any,
        channel_columns: list[str] | None = None,
        norm_type: str | None = None,
        known_tensors: KnownTensorViews | None = None,
    ) -> None:
        self.inner = inner
        self.channel_columns = channel_columns
        self.norm_type = norm_type
        self.known_tensors = known_tensors

    def as_tensor(self, X: pd.DataFrame) -> NDArray[Any]:
        """Return the channel tensor of X, reusing a cached tensor if allowed."""
        # The cache holds unnormalized tensors, so it only serves norm_type=None.
        if self.known_tensors is not None and self.norm_type is None:
            known = self.known_tensors.get(X)
            if known is not None:
                return known
        return convert_to_3d_array(X, self.channel_columns_, norm_type=self.norm_type)

    def fit(self, X: pd.DataFrame, y: NDArray[Any]) -> ChannelViewEstimator:
        """Resolve the channel columns and fit the inner estimator on the tensor."""
        self.channel_columns_ = self.channel_columns or get_channel_columns(X)
        self.inner.fit(self.as_tensor(X), y)
        return self

    def predict(self, X: pd.DataFrame) -> NDArray[Any]:
        """Return the inner estimator's labels for the channel tensor of X."""
        return cast("NDArray[Any]", self.inner.predict(self.as_tensor(X)))


class MetadataViewEstimator:
    """Fit an inner estimator on the metadata features of a DataFrame.

    Parameters
    ----------
    inner : estimator
        Model with ``fit`` and ``predict`` on a feature matrix or DataFrame.
    target_column : str, default=DEFECT_CLASS_COLUMN
        Label column, excluded from the features.
    channel_columns : list of str, default=None
        Channel columns to exclude. None means the channel columns detected in ``fit``.
    config : dict, default=None
        Column exclusions for ``fit_metadata_features``. None loads the default exclusions.
    native_category_columns : list of str, default=None
        Categorical columns kept as pandas categories instead of one-hot encoded.

    Attributes
    ----------
    fit_state_ : dict
        Feature state from ``fit``, reapplied to new data in ``predict``.
    """

    def __init__(
        self,
        inner: Any,
        target_column: str = DEFECT_CLASS_COLUMN,
        channel_columns: list[str] | None = None,
        config: dict[str, Any] | None = None,
        native_category_columns: list[str] | None = None,
    ) -> None:
        self.inner = inner
        self.target_column = target_column
        self.channel_columns = channel_columns
        self.config = config
        self.native_category_columns = native_category_columns

    def as_matrix(self, df_meta: pd.DataFrame) -> pd.DataFrame | NDArray[Any]:
        """Return an ndarray unless category columns require the DataFrame."""
        if df_meta.select_dtypes(include=["category"]).columns.empty:
            return df_meta.to_numpy()
        return df_meta

    def fit(self, X: pd.DataFrame, y: NDArray[Any]) -> MetadataViewEstimator:
        """Derive metadata features from X and fit the inner estimator on them."""
        channel_columns = self.channel_columns or get_channel_columns(X)
        df_meta, fit_state = fit_metadata_features(
            X, self.target_column, channel_columns, self.config, self.native_category_columns
        )
        self.fit_state_ = fit_state
        self.inner.fit(self.as_matrix(df_meta), y)
        return self

    def predict(self, X: pd.DataFrame) -> NDArray[Any]:
        """Return the inner estimator's labels for the metadata features of X."""
        df_meta = transform_metadata_features(X, self.fit_state_)
        return cast("NDArray[Any]", self.inner.predict(self.as_matrix(df_meta)))
