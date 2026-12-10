"""Curated sample population without signals, cached as parquet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lib import paths
from lib.columns import CHANNEL_COLUMNS, FACTORY_COLUMN
from lib.constants import SAMPLE_ID_COLUMN
from lib.logging_setup import get_logger
from lib.preprocessing import nan_timeseries_mask
from lib.splits.factory_data import (
    FACTORY_A_EXCLUDE_GROUPS,
    FACTORY_A_GROUP_MAP,
    FACTORY_B_EXCLUDE_GROUPS,
    FACTORY_B_GROUP_MAP,
    REDUCED_PARQUET_FILTERS,
    apply_factory_filters,
)
from lib.splits.sample_identity import (
    assign_material_group,
    assign_sample_ids,
    consolidate_conv_material,
)

logger = get_logger(__name__)

BATCH_SIZE = 100_000

NAN_SURROGATE = [float("nan")]
OK_SURROGATE = [0.0]

FACTORIES = [
    ("B", FACTORY_B_GROUP_MAP, FACTORY_B_EXCLUDE_GROUPS),
    ("A", FACTORY_A_GROUP_MAP, FACTORY_A_EXCLUDE_GROUPS),
]

CACHE_FILE = "population_meta.parquet"


def cache_path() -> Path:
    """Return the population cache file below the data directory."""
    return paths.data_dir() / "cache" / CACHE_FILE


def signal_surrogate(value: object) -> list[float] | None:
    """Replace a signal by a one-element list that keeps only its NaN status."""
    if value is None:
        return None
    return NAN_SURROGATE if bool(np.isnan(np.asarray(value, dtype=float)).any()) else OK_SURROGATE


def load_factory_metadata(parquet_path: str) -> pd.DataFrame:
    """Read one factory file with signals replaced by NaN surrogates.

    The surrogates keep memory low while the NaN filters for full signals still
    give the same result.

    Parameters
    ----------
    parquet_path : str
        Path to the factory parquet file.

    Returns
    -------
    DataFrame
        All rows and columns in original schema order, with each present
        signal column in ``CHANNEL_COLUMNS`` replaced by ``NAN_SURROGATE``,
        ``OK_SURROGATE`` or ``None``.
    """
    parquet_file = pq.ParquetFile(parquet_path)
    all_columns = [field.name for field in parquet_file.schema_arrow]
    present_signals = [column for column in CHANNEL_COLUMNS if column in all_columns]
    meta_columns = [column for column in all_columns if column not in present_signals]

    frame = pd.concat(
        [batch.to_pandas() for batch in parquet_file.iter_batches(batch_size=BATCH_SIZE, columns=meta_columns)],
        ignore_index=True,
    )
    for column in present_signals:
        parts = [
            batch.to_pandas()[column].map(signal_surrogate)
            for batch in parquet_file.iter_batches(batch_size=BATCH_SIZE, columns=[column])
        ]
        frame[column] = pd.concat(parts, ignore_index=True)
    return frame[all_columns]


def apply_parquet_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Apply ``REDUCED_PARQUET_FILTERS`` to an in-memory frame.

    Returns the filtered frame and the filter columns absent from it. Raises
    ValueError for operators other than ``==``.
    """
    skipped = []
    for column, op, val in REDUCED_PARQUET_FILTERS:
        if op != "==":
            raise ValueError(f"Unsupported predicate in the load filter: {column} {op} {val}")
        if column not in df.columns:
            skipped.append(column)
            continue
        df = df[df[column] == val]
    return df, skipped


def build_population() -> pd.DataFrame:
    """Build the curated population of both factories without signal columns."""
    frames = []
    for factory, group_map, excluded in FACTORIES:
        logger.info("Loading factory %s", factory)
        df = load_factory_metadata(str(paths.factory_file(factory)))
        # ids from raw row positions before any filter, as in the streaming pool build
        df[SAMPLE_ID_COLUMN] = assign_sample_ids(df, factory, 0)
        df[FACTORY_COLUMN] = factory
        df, _ = apply_parquet_filters(df)
        frames.append(apply_factory_filters(df, factory, group_map, excluded))

    common = sorted(set.intersection(*(set(f.columns) for f in frames)))
    merged = pd.concat([f[common] for f in frames], axis=0, ignore_index=True)

    merged = merged.loc[~nan_timeseries_mask(merged, CHANNEL_COLUMNS)].reset_index(drop=True)
    merged = merged.drop(columns=[column for column in CHANNEL_COLUMNS if column in merged.columns])

    verify_population(merged, "build")
    return merged


def verify_population(population: pd.DataFrame, source: str) -> None:
    """Raise RuntimeError if the population lacks the sample id column."""
    if SAMPLE_ID_COLUMN not in population.columns:
        raise RuntimeError(
            f"Population without a {SAMPLE_ID_COLUMN} column ({source}); "
            "outdated cache, delete it or pass refresh=True to load_population."
        )


def load_population(path: Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """Return the cached population, building and caching it if needed.

    Parameters
    ----------
    path : Path, default=None
        Cache file. None uses ``cache_path()``.
    refresh : bool, default=False
        Rebuild even if the cache exists.

    Returns
    -------
    DataFrame
    """
    path = cache_path() if path is None else path
    if path.exists() and not refresh:
        logger.info("Population from cache: %s", path.name)
        cached = pd.read_parquet(path)
        verify_population(cached, f"cache {path.name}")
        return cached

    population = build_population()
    path.parent.mkdir(parents=True, exist_ok=True)
    population.to_parquet(path, index=False)
    logger.info("Population built and cached: %s (%d rows)", path.name, len(population))
    return population


def material_groups(population: pd.DataFrame) -> pd.Series:
    """Return the material group of each population row."""
    return assign_material_group(consolidate_conv_material(population))
