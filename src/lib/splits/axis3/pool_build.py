"""Streaming build of homogeneous pools from the factory files."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lib import paths
from lib.columns import FACTORY_COLUMN
from lib.logging_setup import get_logger
from lib.splits import factory_data
from lib.splits.axis3.binning import assign_local_thickness_bins
from lib.splits.axis3.layout import (
    BATCH_SIZE,
    CUTS,
    DEFECT_CLASS_COL,
    DEFECT_GROUP_COL,
    POINT_COLUMN,
    SAMPLE_ID_COL,
    THICKNESS_BIN_GLOBAL_COL,
    THICKNESS_BIN_LOCAL_COL,
    THICKNESS_COL,
    THICKNESS_LABELS,
    cut_dir,
)
from lib.splits.population import FACTORIES
from lib.splits.sample_identity import (
    CONV_LOW_CARBON_COL,
    IF_COL,
    MATERIAL_GROUP_COL,
    MILD_COL,
    RAW_MATERIAL_COLS,
    assign_material_group,
    assign_sample_ids,
    consolidate_conv_material,
)

logger = get_logger(__name__)

TIMESERIES_PADDING = factory_data.TIMESERIES_PADDING

TS_COLS = ["resistance", "displacement", "force"]
LOG_BATCH_INTERVAL = 5


def consolidated_output_columns(base_cols: list[str]) -> list[str]:
    """Return output columns with mild and IF steel merged into one column."""
    return [CONV_LOW_CARBON_COL if column == MILD_COL else column for column in base_cols if column != IF_COL]


def clean_batch(bdf: pd.DataFrame, group_map: dict[str, str], excluded_groups: set[str]) -> pd.DataFrame:
    """Harmonize the labels of one batch."""
    return factory_data.harmonize_labels(bdf, group_map, excluded_groups)


def pad_and_cast_timeseries(bdf: pd.DataFrame) -> pd.DataFrame:
    """Pad the configured signals and cast the others to float32 arrays."""
    bdf = factory_data.pad_timeseries(bdf)
    for column in TS_COLS:
        if column in bdf.columns and column not in TIMESERIES_PADDING:
            bdf[column] = [np.asarray(r, dtype=np.float32) for r in bdf[column].values]
    return bdf


def common_columns() -> list[str]:
    """Return the columns present in both factory files, in factory B order.

    Raises KeyError if a required column is missing.
    """
    schemas = {factory: pq.ParquetFile(paths.factory_file(factory)).schema_arrow.names for factory, _, _ in FACTORIES}
    factory_b, factory_a = schemas["B"], set(schemas["A"])
    cols = [column for column in factory_b if column in factory_a]
    for needed in RAW_MATERIAL_COLS + TS_COLS + [THICKNESS_COL, DEFECT_GROUP_COL, DEFECT_CLASS_COL, POINT_COLUMN]:
        if needed not in cols:
            raise KeyError(f"Required column '{needed}' not present in both factories")
    return cols


def pool_routes(bdf: pd.DataFrame) -> Iterator[tuple[str, tuple[str, str], pd.DataFrame]]:
    """Yield ``(cut, (material, bin), rows)`` for every non-empty pool of a batch."""
    for cut, bin_col in CUTS.items():
        for (material, tbin), sub in bdf.groupby([MATERIAL_GROUP_COL, bin_col], observed=True):
            if len(sub):
                yield cut, (material, tbin), sub


def write_pool(
    writers: dict[tuple[str, str], pq.ParquetWriter],
    key: tuple[str, str],
    sub: pd.DataFrame,
    cols: list[str],
    output_dir: Path,
) -> None:
    """Append rows to the pool writer of ``key``, opening it on first use."""
    table = pa.Table.from_pandas(sub[cols], preserve_index=False)
    if key not in writers:
        path = output_dir / f"pool_{key[0]}_{key[1]}.parquet"
        writers[key] = pq.ParquetWriter(path, table.schema)
    else:
        table = table.cast(writers[key].schema)
    writers[key].write_table(table)


def prepare_batch(
    bdf: pd.DataFrame,
    factory: str,
    group_map: dict[str, str],
    excluded_groups: set[str],
    global_edges: list[float],
    local_edges: dict[str, list[float]],
) -> pd.DataFrame:
    """Add labels, material group, thickness bins and padded signals to a batch."""
    bdf = clean_batch(bdf, group_map, excluded_groups)
    bdf = consolidate_conv_material(bdf)
    bdf[MATERIAL_GROUP_COL] = assign_material_group(bdf)
    bdf[THICKNESS_BIN_GLOBAL_COL] = pd.cut(bdf[THICKNESS_COL], bins=global_edges, labels=THICKNESS_LABELS).astype(str)
    bdf[THICKNESS_BIN_LOCAL_COL] = assign_local_thickness_bins(bdf, local_edges)
    bdf[FACTORY_COLUMN] = factory
    return pad_and_cast_timeseries(bdf)


def build_pools_streaming(global_edges: list[float], local_edges: dict[str, list[float]], whitelist: set[str]) -> int:
    """Stream both factory files into pool parquet files for every cut.

    Only whitelisted sample ids are kept. Each batch gets harmonized labels, a
    material group, global and local thickness bins and padded signals before it
    is routed to its pools.

    Parameters
    ----------
    global_edges : list of float
        Thickness bin edges of the global cut.
    local_edges : dict of str to list of float
        Thickness bin edges per material group for the local cut.
    whitelist : set of str
        Sample ids of the curated population.

    Returns
    -------
    int
        Number of rows kept, which every cut writes once.
    """
    for cut in CUTS:
        cut_dir(cut, "pools").mkdir(parents=True, exist_ok=True)
    base_cols = common_columns()
    out_base_cols = consolidated_output_columns(base_cols)
    out_cols = [*out_base_cols, SAMPLE_ID_COL, MATERIAL_GROUP_COL, *CUTS.values(), FACTORY_COLUMN]

    pool_writers: dict[str, dict[tuple[str, str], pq.ParquetWriter]] = {cut: {} for cut in CUTS}
    n_kept = 0

    try:
        for factory, group_map, excluded in FACTORIES:
            pf = pq.ParquetFile(paths.factory_file(factory))
            logger.info("Pass 2 %s: streaming %d rows in batches of %d", factory, pf.metadata.num_rows, BATCH_SIZE)
            row_offset = 0
            for bi, batch in enumerate(pf.iter_batches(batch_size=BATCH_SIZE, columns=base_cols)):
                bdf = batch.to_pandas()
                # Ids from raw row positions before any filter, as in build_population.
                bdf[SAMPLE_ID_COL] = assign_sample_ids(bdf, factory, row_offset)
                row_offset += len(bdf)
                bdf = bdf[bdf[SAMPLE_ID_COL].isin(whitelist)]
                if bdf.empty:
                    continue
                bdf = prepare_batch(bdf, factory, group_map, excluded, global_edges, local_edges)
                n_kept += len(bdf)

                for cut, key, sub in pool_routes(bdf):
                    write_pool(pool_writers[cut], key, sub, out_cols, cut_dir(cut, "pools"))
                if (bi + 1) % LOG_BATCH_INTERVAL == 0:
                    logger.info("  %s: processed %d batches", factory, bi + 1)
    finally:
        for writers in pool_writers.values():
            for writer in writers.values():
                writer.close()
    return n_kept
