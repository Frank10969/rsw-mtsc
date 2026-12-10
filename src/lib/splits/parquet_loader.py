"""Parquet loading with optional chunking, filters and memory downcasting."""

import operator
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lib.logging_setup import get_logger

logger = get_logger(__name__)

FILTER_OPERATORS: dict[str, Callable[[Any, Any], Any]] = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}


def load_parquet_data(
    parquet_path: str,
    columns: list[str] | None = None,
    use_chunked: bool = False,
    chunk_size: int = 100_000,
    optimize_memory: bool = True,
    filters: list[tuple] | None = None,
    timeseries_columns: list[str] | None = None,
    drop_na: bool = False,
) -> pd.DataFrame:
    """Load a parquet file into a DataFrame and clean it.

    Parameters
    ----------
    parquet_path : str
        File with suffix ``.parquet`` or ``.pq``.
    columns : list of str, default=None
        Columns to read. None reads all.
    use_chunked : bool, default=False
        Read record batches with ``load_parquet_chunked``.
    chunk_size : int
        Rows per batch when chunked.
    optimize_memory : bool, default=True
        Downcast numeric columns with ``optimize_dataframe_memory``.
    filters : list of tuple, default=None
        ``(column, op, value)`` row filters.
    timeseries_columns : list of str, default=None
        Drop rows whose series in these columns is missing, empty or contains NaN.
    drop_na : bool, default=False
        Drop rows with any NaN.

    Returns
    -------
    DataFrame
        Sorted by ``timestamp`` if that column exists.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the suffix is not a parquet suffix.
    """
    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    ext = os.path.splitext(parquet_path)[1].lower()
    if ext not in (".parquet", ".pq"):
        raise ValueError(f"Expected a parquet file, got: {ext}")

    logger.info("Loading parquet data from: %s", parquet_path)

    # chunked path filters per batch, so peak memory stays low
    if use_chunked:
        df = load_parquet_chunked(parquet_path, columns, chunk_size, filters)
    else:
        df = pd.read_parquet(parquet_path, columns=columns, filters=filters, engine="pyarrow")

    initial_rows = len(df)  # after the read filters, so the removed share ignores them
    logger.info("Loaded %d samples with %d columns from parquet", initial_rows, df.shape[1])

    if timeseries_columns:
        df = drop_missing_or_nan_series(df, timeseries_columns)

    # dropna does not look inside series cells
    if drop_na:
        rows_before = len(df)
        df = df.dropna(axis=0, how="any")
        rows_removed = rows_before - len(df)
        if rows_removed > 0:
            logger.info("Removed %d rows with NaN values (dropna)", rows_removed)

    if optimize_memory:
        df = optimize_dataframe_memory(df)

    final_rows = len(df)
    total_removed = initial_rows - final_rows
    if total_removed > 0:
        logger.info(
            "Total rows removed during cleaning: %d (%.1f%%)",
            total_removed,
            total_removed / initial_rows * 100,
        )
    logger.info("Final dataset: %d samples with %d columns", final_rows, df.shape[1])

    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def is_complete_series(series: Any) -> bool:
    """Return whether a series is present, not empty and free of NaN."""
    if series is None or len(series) == 0:
        return False
    return not np.any(np.isnan(series))


def drop_missing_or_nan_series(df: pd.DataFrame, timeseries_columns: list[str]) -> pd.DataFrame:
    """Drop rows whose series in the given columns is missing, empty or has NaN."""
    for column in timeseries_columns:
        if column not in df.columns:
            continue
        rows_before = len(df)
        df = df[df[column].apply(is_complete_series)]
        rows_removed = rows_before - len(df)
        if rows_removed > 0:
            logger.info("Removed %d rows with NaN in '%s' time series", rows_removed, column)
    return df


def load_parquet_chunked(
    parquet_path: str, columns: list[str] | None, chunk_size: int, filters: list[tuple] | None = None
) -> pd.DataFrame:
    """Read a parquet file batch by batch, filtering rows per batch.

    Supported operators are ``==``, ``!=``, ``>``, ``<``, ``>=`` and ``<=``.
    Filters on absent columns and unknown operators are ignored. Returns an
    empty DataFrame if no rows remain.
    """
    parquet_file = pq.ParquetFile(parquet_path)
    chunks = []

    total_rows = parquet_file.metadata.num_rows
    logger.info("Loading %d rows in chunks of %d", total_rows, chunk_size)

    for batch in parquet_file.iter_batches(batch_size=chunk_size, columns=columns):
        chunk_df = batch.to_pandas()

        if filters:
            for column, op, val in filters:
                if column in chunk_df.columns:
                    op_fn = FILTER_OPERATORS.get(op)
                    if op_fn is not None:
                        chunk_df = chunk_df[op_fn(chunk_df[column], val)]

        if len(chunk_df) > 0:
            chunks.append(chunk_df)
        logger.info("Processed chunk: %d rows after filtering", len(chunk_df))

    if not chunks:
        return pd.DataFrame()

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    return df


def is_timeseries_column(series: pd.Series) -> bool:
    """Return True if the first non-null value is a list, tuple or ndarray."""
    if series.empty:
        return False
    first_valid = series.dropna().iloc[0] if not series.dropna().empty else None
    if first_valid is None:
        return False
    return isinstance(first_valid, (list, tuple, np.ndarray))


def optimize_dataframe_memory(df: pd.DataFrame, skip_timeseries: bool = True) -> pd.DataFrame:
    """Downcast float64 and int64 columns in place and return ``df``.

    With ``skip_timeseries=False``, object columns that are not series columns
    become categoricals when they have fewer unique values than half their rows.
    """
    for column in df.columns:
        col_type = df[column].dtype

        if col_type == "object":
            if skip_timeseries:
                continue
            if not is_timeseries_column(df[column]):
                try:
                    num_unique = df[column].nunique()
                    num_total = len(df[column])
                    if num_unique / num_total < 0.5:
                        df[column] = df[column].astype("category")
                except (TypeError, ValueError):
                    continue
        elif col_type == "float64":
            df[column] = pd.to_numeric(df[column], downcast="float")
        elif col_type == "int64":
            df[column] = pd.to_numeric(df[column], downcast="integer")

    return df
