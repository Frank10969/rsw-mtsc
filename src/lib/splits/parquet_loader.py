import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lib.logging_setup import get_logger

logger = get_logger(__name__)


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
    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    ext = os.path.splitext(parquet_path)[1].lower()
    if ext not in (".parquet", ".pq"):
        raise ValueError(f"Expected a parquet file, got: {ext}")

    logger.info(f"Loading parquet data from: {parquet_path}")

    if use_chunked:
        df = load_parquet_chunked(parquet_path, columns, chunk_size, filters)
    else:
        df = pd.read_parquet(parquet_path, columns=columns, filters=filters, engine="pyarrow")

    initial_rows = len(df)
    logger.info(f"Loaded {initial_rows:,} samples with {df.shape[1]} columns from parquet")

    if timeseries_columns:
        for ts_col in timeseries_columns:
            if ts_col in df.columns:
                mask = df[ts_col].apply(lambda x: not np.any(np.isnan(x)) if x is not None and len(x) > 0 else False)
                rows_before = len(df)
                df = df[mask]
                rows_removed = rows_before - len(df)
                if rows_removed > 0:
                    logger.info(f"Removed {rows_removed:,} rows with NaN in '{ts_col}' time series")

    if drop_na:
        rows_before = len(df)
        df = df.dropna(axis=0, how="any")
        rows_removed = rows_before - len(df)
        if rows_removed > 0:
            logger.info(f"Removed {rows_removed:,} rows with NaN values (dropna)")

    if optimize_memory:
        df = optimize_dataframe_memory(df)

    final_rows = len(df)
    total_removed = initial_rows - final_rows
    if total_removed > 0:
        logger.info(
            f"Total rows removed during cleaning: {total_removed:,} ({total_removed / initial_rows * 100:.1f}%)"
        )
    logger.info(f"Final dataset: {final_rows:,} samples with {df.shape[1]} columns")

    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def load_parquet_chunked(
    parquet_path: str, columns: list[str] | None, chunk_size: int, filters: list[tuple] | None = None
) -> pd.DataFrame:
    parquet_file = pq.ParquetFile(parquet_path)
    chunks = []

    total_rows = parquet_file.metadata.num_rows
    logger.info(f"Loading {total_rows:,} rows in chunks of {chunk_size:,}")

    for batch in parquet_file.iter_batches(batch_size=chunk_size, columns=columns):
        chunk_df = batch.to_pandas()

        if filters:
            for column, op, val in filters:
                if column in chunk_df.columns:
                    if op == "==":
                        chunk_df = chunk_df[chunk_df[column] == val]
                    elif op == "!=":
                        chunk_df = chunk_df[chunk_df[column] != val]
                    elif op == ">":
                        chunk_df = chunk_df[chunk_df[column] > val]
                    elif op == "<":
                        chunk_df = chunk_df[chunk_df[column] < val]
                    elif op == ">=":
                        chunk_df = chunk_df[chunk_df[column] >= val]
                    elif op == "<=":
                        chunk_df = chunk_df[chunk_df[column] <= val]

        if len(chunk_df) > 0:
            chunks.append(chunk_df)
        logger.info(f"Processed chunk: {len(chunk_df):,} rows after filtering")

    if not chunks:
        return pd.DataFrame()

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    return df


def is_timeseries_column(series: pd.Series) -> bool:
    if series.empty:
        return False
    first_valid = series.dropna().iloc[0] if not series.dropna().empty else None
    if first_valid is None:
        return False
    return isinstance(first_valid, (list, tuple, np.ndarray))


def optimize_dataframe_memory(df: pd.DataFrame, skip_timeseries: bool = True) -> pd.DataFrame:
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
