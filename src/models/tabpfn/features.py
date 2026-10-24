"""Metadata feature selection for TabPFN."""

from __future__ import annotations

from typing import Any

import pandas as pd

from lib.columns import ALWAYS_EXCLUDED_COLUMNS, metadata_exclusions
from lib.logging_setup import get_logger
from lib.metadata_features import is_metadata_column

logger = get_logger(__name__)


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
