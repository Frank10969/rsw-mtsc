"""D-M and D-HI level files materialized from pool files and manifests."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lib.logging_setup import get_logger
from lib.splits.axis3.layout import (
    BATCH_SIZE,
    DHI_KIND,
    DM_KIND,
    POOLS_KIND,
    SAMPLE_ID_COL,
    SPLITS_KIND,
    TEST_LABEL,
    THICKNESS_LABELS,
    TRAIN_LABEL,
    cut_dir,
)
from lib.splits.sample_identity import MATERIAL_GROUPS

logger = get_logger(__name__)


def read_manifest_sample_ids(path: Path) -> set[str]:
    """Return the sample ids listed in a manifest file."""
    return set(pd.read_parquet(path, columns=[SAMPLE_ID_COL])[SAMPLE_ID_COL])


def materialize_level(source_paths: list[Path], sample_ids: set[str], output_path: Path) -> int:
    """Copy the rows of ``sample_ids`` from pool files into one parquet file.

    Missing source files are skipped with a warning.

    Parameters
    ----------
    source_paths : list of Path
        Pool parquet files to read in batches.
    sample_ids : set of str
        Sample ids to retain.
    output_path : Path
        Destination parquet file. Parent directories are created if missing.

    Returns
    -------
    int
        Number of rows written. A value of 0 means no row matched and no file
        was created.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    n_written = 0
    for path in source_paths:
        if not path.exists():
            logger.warning("Pool file %s does not exist - skipped in materialization", path)
            continue
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=BATCH_SIZE):
            batch_df = batch.to_pandas()
            filtered = batch_df[batch_df[SAMPLE_ID_COL].isin(sample_ids)]
            if filtered.empty:
                continue
            table = pa.Table.from_pandas(filtered, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema)
            else:
                table = table.cast(writer.schema)
            writer.write_table(table)
            n_written += len(filtered)
    if writer is not None:
        writer.close()
    return n_written


def reconcile_row_count(n_written: int, n_expected: int, label: str) -> bool:
    """Log and return whether written and expected row counts match."""
    if n_written != n_expected:
        logger.error("Reconciliation failed (%s): wrote %d rows, manifest has %d", label, n_written, n_expected)
        return False
    logger.info("Reconciliation ok (%s): %d rows", label, n_written)
    return True


def dm_source_paths(cut: str, material: str) -> list[Path]:
    """Return the pool files of one material group."""
    return [cut_dir(cut, POOLS_KIND) / f"pool_{material}_{tbin}.parquet" for tbin in THICKNESS_LABELS]


def dhi_source_paths(cut: str) -> list[Path]:
    """Return the pool files of all material groups and thickness bins."""
    return [
        cut_dir(cut, POOLS_KIND) / f"pool_{material}_{tbin}.parquet"
        for material in MATERIAL_GROUPS
        for tbin in THICKNESS_LABELS
    ]


def materialize_cut_levels(cut: str) -> bool:
    """Write the D-M and D-HI train and test files of one cut.

    Returns False if a row count disagrees with its manifest.
    """
    ok = True
    for material in MATERIAL_GROUPS:
        for split in (TRAIN_LABEL, TEST_LABEL):
            manifest_path = cut_dir(cut, SPLITS_KIND) / f"manifest_dm_{material}_{split}.parquet"
            sample_ids = read_manifest_sample_ids(manifest_path)
            n_written = materialize_level(
                dm_source_paths(cut, material),
                sample_ids,
                cut_dir(cut, DM_KIND) / f"{material}_{split}.parquet",
            )
            if not reconcile_row_count(n_written, len(sample_ids), f"{cut} dm {material} {split}"):
                ok = False
    for split in (TRAIN_LABEL, TEST_LABEL):
        manifest_path = cut_dir(cut, SPLITS_KIND) / f"manifest_dhi_{split}.parquet"
        sample_ids = read_manifest_sample_ids(manifest_path)
        n_written = materialize_level(dhi_source_paths(cut), sample_ids, cut_dir(cut, DHI_KIND) / f"{split}.parquet")
        if not reconcile_row_count(n_written, len(sample_ids), f"{cut} dhi {split}"):
            ok = False
    return ok
