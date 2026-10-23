from __future__ import annotations

import numpy as np
import pandas as pd

from lib.schema import DatasetSchema

N_TIMEPOINTS = 800


def detect_array_columns(df: pd.DataFrame, sample_size: int = 5) -> list[str]:
    array_columns: list[str] = []
    for column in df.columns:
        for i, val in enumerate(df[column].dropna().values):
            if isinstance(val, np.ndarray):
                array_columns.append(column)
                break
            if i >= sample_size - 1:
                break
    return array_columns


def get_channel_columns(df: pd.DataFrame, schema: DatasetSchema | None = None) -> list[str]:
    array_columns = detect_array_columns(df)
    prefix = "ALL" if schema is None else schema.channel_prefix
    if not prefix:
        return list(array_columns)
    return [column for column in array_columns if prefix in column]


__all__ = [
    "N_TIMEPOINTS",
    "detect_array_columns",
    "get_channel_columns",
]
