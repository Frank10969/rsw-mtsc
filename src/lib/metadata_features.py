"""Tabular metadata features fitted on train and applied to other splits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lib.columns import ALWAYS_EXCLUDED_COLUMNS, metadata_exclusions
from lib.config_base import ModelConfig
from lib.logging_setup import get_logger

logger = get_logger(__name__)


def is_metadata_column(
    column: str,
    df: pd.DataFrame,
    exclude_columns: set[str],
    exclude_keywords: list[str],
) -> bool:
    """Return True for a scalar, non-datetime column that is not excluded.

    Keywords match case-insensitively as substrings. The first row decides
    whether a column holds arrays or timestamps.
    """
    if column in exclude_columns:
        return False
    col_upper = column.upper()
    if any(keyword.upper() in col_upper for keyword in exclude_keywords):
        return False
    if isinstance(df[column].iloc[0], (list, np.ndarray)):
        return False
    return not (pd.api.types.is_datetime64_any_dtype(df[column]) or isinstance(df[column].iloc[0], pd.Timestamp))


def select_metadata_columns(
    df: pd.DataFrame,
    target_column: str,
    channel_columns: list[str],
    config: dict[str, Any] | ModelConfig | None = None,
) -> list[str]:
    """Return the scalar, non-datetime columns of ``df`` not excluded by config.

    Parameters
    ----------
    df : DataFrame
        Input rows.
    target_column : str
        Label column, always excluded.
    channel_columns : list of str
        Signal columns, always excluded.
    config : dict or ModelConfig, default=None
        Source of ``EXCLUDE_METADATA_COLUMNS`` and ``EXCLUDE_COLUMN_KEYWORDS``.
        None reads them with ``metadata_exclusions()``.

    Returns
    -------
    list of str
        Selected metadata column names in frame order.
    """
    exclude_columns = set(ALWAYS_EXCLUDED_COLUMNS) | {target_column}
    exclude_keywords: list[str] = []

    if isinstance(config, ModelConfig):
        config = config.asdict()
    if config is None:
        config = metadata_exclusions()
    if config:
        if "EXCLUDE_METADATA_COLUMNS" in config:
            exclude_columns |= set(config["EXCLUDE_METADATA_COLUMNS"])
        if "EXCLUDE_COLUMN_KEYWORDS" in config:
            exclude_keywords = list(config["EXCLUDE_COLUMN_KEYWORDS"])

    exclude_columns.update(channel_columns)
    return [column for column in df.columns if is_metadata_column(column, df, exclude_columns, exclude_keywords)]


def fit_metadata_features(
    df_train: pd.DataFrame,
    target_column: str,
    channel_columns: list[str],
    config: dict[str, Any] | ModelConfig | None = None,
    native_category_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select and encode metadata columns on the training frame.

    Object and category columns are one-hot encoded with the first level dropped,
    except ``native_category_columns``, which become pandas categoricals with the
    levels seen in training. Numeric NaNs become 0.

    Parameters
    ----------
    df_train : DataFrame
        Training rows.
    target_column : str
        Label column, always excluded.
    channel_columns : list of str
        Signal columns, always excluded.
    config : dict or ModelConfig, default=None
        Source of ``EXCLUDE_METADATA_COLUMNS`` and ``EXCLUDE_COLUMN_KEYWORDS``.
        None reads them with ``metadata_exclusions()``.
    native_category_columns : list of str, default=None
        Categorical columns kept as categoricals for models with native support.

    Returns
    -------
    df_meta : DataFrame
        Encoded training features.
    fit_state : dict
        Columns and levels for ``transform_metadata_features``.
    """
    metadata_cols = select_metadata_columns(df_train, target_column, channel_columns, config)

    df_meta = df_train[metadata_cols].copy()

    all_cat_cols = list(df_meta.select_dtypes(include=["object", "category"]).columns)
    native_cols = [column for column in all_cat_cols if column in (native_category_columns or [])]
    cat_cols = [column for column in all_cat_cols if column not in native_cols]
    category_levels: dict[str, list[Any]] = {}
    for column in native_cols:
        levels = sorted(df_meta[column].dropna().unique().tolist())
        category_levels[column] = levels
        df_meta[column] = pd.Categorical(df_meta[column], categories=levels)
    if cat_cols:
        df_meta = pd.get_dummies(df_meta, columns=cat_cols, drop_first=True)

    out_columns = list(df_meta.columns)

    num_cols = df_meta.select_dtypes(include=["number"]).columns
    df_meta[num_cols] = df_meta[num_cols].fillna(0)

    fit_state = {
        "metadata_cols": metadata_cols,
        "cat_cols": cat_cols,
        "out_columns": out_columns,
        "category_levels": category_levels,
    }
    return df_meta, fit_state


def transform_metadata_features(df_test: pd.DataFrame, fit_state: dict[str, Any]) -> pd.DataFrame:
    """Encode ``df_test`` with the columns and levels fixed in ``fit_state``.

    Dummy columns absent from ``df_test`` are added as 0 and unseen ones dropped,
    so the output columns match the training output.
    """
    df_meta = df_test[fit_state["metadata_cols"]].copy()
    for column, levels in fit_state.get("category_levels", {}).items():
        df_meta[column] = pd.Categorical(df_meta[column], categories=levels)
    if fit_state["cat_cols"]:
        df_meta = pd.get_dummies(df_meta, columns=fit_state["cat_cols"], drop_first=True)
    df_meta = df_meta.reindex(columns=fit_state["out_columns"], fill_value=0)
    assert set(df_meta.columns) == set(fit_state["out_columns"]), (
        "transform_metadata_features column drift after reindex"
    )
    num_cols = df_meta.select_dtypes(include=["number"]).columns
    df_meta[num_cols] = df_meta[num_cols].fillna(0)
    return df_meta
