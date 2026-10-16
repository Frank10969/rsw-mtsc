from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lib.columns import ALWAYS_EXCLUDED_COLUMNS, metadata_exclusions
from lib.config_base import ModelConfig
from lib.logging_setup import get_logger

logger = get_logger(__name__)


def is_metadata_column(
    col: str,
    df: pd.DataFrame,
    exclude_columns: set[str],
    exclude_keywords: list[str],
) -> bool:
    if col in exclude_columns:
        return False
    col_upper = col.upper()
    if any(kw.upper() in col_upper for kw in exclude_keywords):
        return False
    if isinstance(df[col].iloc[0], (list, np.ndarray)):
        return False
    return not (pd.api.types.is_datetime64_any_dtype(df[col]) or isinstance(df[col].iloc[0], pd.Timestamp))


def fit_metadata_features(
    df_train: pd.DataFrame,
    target_column: str,
    channel_columns: list[str],
    config: dict[str, Any] | ModelConfig | None = None,
    native_category_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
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
            exclude_keywords = config["EXCLUDE_COLUMN_KEYWORDS"]

    exclude_columns.update(channel_columns)

    metadata_cols = [
        col for col in df_train.columns if is_metadata_column(col, df_train, exclude_columns, exclude_keywords)
    ]

    df_meta = df_train[metadata_cols].copy()

    all_cat_cols = list(df_meta.select_dtypes(include=["object", "category"]).columns)
    native_cols = [col for col in all_cat_cols if col in (native_category_columns or [])]
    cat_cols = [col for col in all_cat_cols if col not in native_cols]
    category_levels: dict[str, list[Any]] = {}
    for col in native_cols:
        levels = sorted(df_meta[col].dropna().unique().tolist())
        category_levels[col] = levels
        df_meta[col] = pd.Categorical(df_meta[col], categories=levels)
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
    df_meta = df_test[fit_state["metadata_cols"]].copy()
    for col, levels in fit_state.get("category_levels", {}).items():
        df_meta[col] = pd.Categorical(df_meta[col], categories=levels)
    if fit_state["cat_cols"]:
        df_meta = pd.get_dummies(df_meta, columns=fit_state["cat_cols"], drop_first=True)
    df_meta = df_meta.reindex(columns=fit_state["out_columns"], fill_value=0)
    assert set(df_meta.columns) == set(fit_state["out_columns"]), (
        "transform_metadata_features column drift after reindex"
    )
    num_cols = df_meta.select_dtypes(include=["number"]).columns
    df_meta[num_cols] = df_meta[num_cols].fillna(0)
    return df_meta
