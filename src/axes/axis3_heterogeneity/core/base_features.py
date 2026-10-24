"""Row selection, catch22 extraction and feature encoding for axis 3."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from axes.axis2_architecture_scaling.core.tabpfn_cell import category_levels, combine_features
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN, metadata_exclusions
from lib.constants import SAMPLE_ID_COLUMN
from lib.data_loading import N_TIMEPOINTS
from lib.feature_extraction import (
    catch22_cache_dir,
    extract_catch22,
    get_catch22_feature_names,
    load_feature_cache,
    save_feature_cache,
)
from lib.io import write_text_atomic
from lib.logging_setup import get_logger
from lib.splits.axis3 import (
    BATCH_SIZE,
    CUTS,
    DEFECT_GROUP_COL,
    FOUR_CLASSES,
    MATERIAL_GROUP_COL,
    TRAIN_LABEL,
    cut_dir,
)
from lib.splits.axis3.layout import DHI_KIND
from lib.tensors import build_tensor
from models.tabpfn.features import get_metadata_features_for_tabpfn

logger = get_logger(__name__)

FEATURE_SPACE_FULL = "full"
FEATURE_SPACE_CATCH22 = "catch22"
FEATURE_SPACE_NONE = "none"

ENCODING_CACHE_FILE = "encoding_dhi_train.json"

AXIS3_EXCLUDED_COLUMNS = [MATERIAL_GROUP_COL, *CUTS.values()]

BLAS_THREAD_LIMIT_JOBS = 8
BLAS_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def limit_blas_threads(n_jobs: int) -> None:
    """Pin BLAS libraries to one thread when catch22 runs many joblib workers."""
    effective = os.cpu_count() or 1 if n_jobs < 0 else n_jobs
    # setdefault keeps thread limits the caller already exported.
    if effective > BLAS_THREAD_LIMIT_JOBS:
        for name in BLAS_THREAD_ENV_VARS:
            os.environ.setdefault(name, "1")
        logger.info("catch22 n_jobs=%d: %s=1", effective, ", ".join(BLAS_THREAD_ENV_VARS))


def subsample_positions(keep: np.ndarray | None, n_total: int, n_rows: int | None, seed: int) -> np.ndarray | None:
    """Draw a sorted random subset of row positions without replacement.

    Parameters
    ----------
    keep : ndarray of int or None
        Candidate positions; None means all ``n_total`` rows.
    n_total : int
        Row count of the source file.
    n_rows : int or None
        Subset size; None or a size at least the pool size returns ``keep`` unchanged.
    seed : int
        Seed of the draw.

    Returns
    -------
    ndarray of int or None
        Sorted positions, or ``keep`` itself when no subsample is drawn.
    """
    if n_rows is None:
        return keep
    pool = np.arange(n_total) if keep is None else keep
    if n_rows >= len(pool):
        return keep
    drawn = np.random.default_rng(seed).choice(len(pool), size=n_rows, replace=False)
    return pool[np.sort(drawn)]


def batch_selection(keep: np.ndarray | None, offset: int, n_batch: int) -> np.ndarray | None:
    """Map global row positions to positions local to one batch; None keeps all."""
    if keep is None:
        return None
    return keep[(keep >= offset) & (keep < offset + n_batch)] - offset


def positions_for_ids(source_path: Path, wanted: set[str]) -> np.ndarray:
    """Return the parquet row positions whose sample id is in ``wanted``."""
    source_ids = pq.read_table(source_path, columns=[SAMPLE_ID_COLUMN]).column(SAMPLE_ID_COLUMN).to_pandas()
    return np.flatnonzero(source_ids.isin(wanted).to_numpy())


def manifest_positions(source_path: Path, manifest_path: Path) -> np.ndarray:
    """Return the row positions of the manifest sample ids in the source file.

    Raises
    ------
    ValueError
        If a manifest sample id is missing from the source file.
    """
    wanted = set(pd.read_parquet(manifest_path, columns=[SAMPLE_ID_COLUMN])[SAMPLE_ID_COLUMN])
    keep = positions_for_ids(source_path, wanted)
    if len(keep) != len(wanted):
        raise ValueError(f"{manifest_path.name}: {len(keep)} of {len(wanted)} sample_id in {source_path.name}")
    return keep


def extract_catch22_streaming(
    path: Path, keep: np.ndarray | None, n_jobs: int, progress_desc: str
) -> tuple[np.ndarray, list[str]]:
    """Extract catch22 features batch by batch from a parquet file of raw curves.

    Parameters
    ----------
    path : Path
        Parquet file with one row per sample and the channel columns.
    keep : ndarray of int or None
        Sorted row positions to extract; None extracts all rows.
    n_jobs : int
        Joblib workers of the catch22 extraction.
    progress_desc : str
        Label for progress bars and log lines.

    Returns
    -------
    features : ndarray of shape (n_selected, n_features)
        catch22 features per channel, rows in file order.
    names : list of str
        Feature names.

    Raises
    ------
    ValueError
        If no row is selected.
    """
    parquet = pq.ParquetFile(path)
    blocks: list[np.ndarray] = []
    names: list[str] = []
    offset = 0
    for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=CHANNEL_COLUMNS):
        frame = batch.to_pandas()
        n_batch = len(frame)
        local = batch_selection(keep, offset, n_batch)
        offset += n_batch
        if local is not None:
            if len(local) == 0:
                continue
            frame = frame.iloc[local].reset_index(drop=True)
        # X has shape (n_batch, n_channels, n_timepoints).
        X = build_tensor(frame, CHANNEL_COLUMNS, N_TIMEPOINTS, apply_znorm=False)
        block, names = extract_catch22(X, channel_names=CHANNEL_COLUMNS, n_jobs=n_jobs, progress_desc=progress_desc)
        blocks.append(block)
        logger.info("%s: %d rows extracted", progress_desc, sum(len(b) for b in blocks))
    if not blocks:
        selected = "all" if keep is None else str(len(keep))
        raise ValueError(f"{path.name}: {progress_desc}: no rows ({selected} positions, {offset} source rows)")
    return np.vstack(blocks), names


def get_or_extract_catch22_split(
    path: Path, cache_path: Path, keep: np.ndarray | None, n_rows: int, n_jobs: int
) -> tuple[np.ndarray, list[str]]:
    """Load catch22 features from cache or extract and cache them.

    A cache whose row count differs from ``n_rows`` is extracted again and overwritten.
    """
    if cache_path.exists():
        features, names, _ = load_feature_cache(cache_path)
        if len(features) == n_rows:
            logger.info("catch22 cache hit: %s", cache_path)
            return features, names
        logger.warning("catch22 cache %s: %d rows, %d expected, re-extract", cache_path, len(features), n_rows)
    features, names = extract_catch22_streaming(path, keep, n_jobs, f"catch22 {cache_path.stem}")
    save_feature_cache(cache_path, features, names)
    return features, names


def read_metadata_frame(path: Path, keep: np.ndarray | None, columns: list[str] | None = None) -> pd.DataFrame:
    """Read metadata columns of a parquet file for the selected rows.

    Parameters
    ----------
    path : Path
        Parquet file of one split side.
    keep : ndarray of int or None
        Row positions to keep; None keeps all rows.
    columns : list of str, default=None
        Columns to read; None reads all columns except the channel columns.

    Returns
    -------
    DataFrame
        Selected rows with a fresh range index.
    """
    if columns is None:
        columns = [name for name in pq.ParquetFile(path).schema_arrow.names if name not in CHANNEL_COLUMNS]
    frame = pq.read_table(path, columns=columns).to_pandas()
    return frame if keep is None else frame.iloc[keep].reset_index(drop=True)


def encode_labels(labels: pd.Series) -> np.ndarray:
    """Encode defect group names as int64 codes in the order of ``FOUR_CLASSES``.

    Raises
    ------
    ValueError
        If a label is not one of ``FOUR_CLASSES``.
    """
    codes = pd.Categorical(labels.astype(str), categories=FOUR_CLASSES).codes
    if (codes < 0).any():
        raise ValueError(f"unknown classes in {DEFECT_GROUP_COL}: {sorted(set(labels[codes < 0]))}")
    return codes.astype(np.int64)


def metadata_features(meta: pd.DataFrame) -> pd.DataFrame:
    """Return the TabPFN metadata features without the axis 3 grouping columns."""
    return get_metadata_features_for_tabpfn(
        meta.drop(columns=AXIS3_EXCLUDED_COLUMNS), TARGET_COLUMN, CHANNEL_COLUMNS, metadata_exclusions(axis2=True)
    )


def build_features(catch22: np.ndarray, names: list[str], meta: pd.DataFrame, feature_space: str) -> pd.DataFrame:
    """Return catch22 features, plus metadata unless the space is catch22."""
    if feature_space == FEATURE_SPACE_CATCH22:
        return pd.DataFrame(catch22, columns=names)
    return combine_features(catch22, names, meta.drop(columns=AXIS3_EXCLUDED_COLUMNS))


def to_global_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Scatter probabilities over fitted classes into one column per class.

    Parameters
    ----------
    proba : ndarray of shape (n_samples, n_fitted_classes)
        Probabilities in the order of ``classes``.
    classes : ndarray of int
        Global class codes the classifier was fitted on.

    Returns
    -------
    ndarray of shape (n_samples, n_classes)
        Probabilities in the order of ``FOUR_CLASSES``; unseen classes get zero.
    """
    out = np.zeros((len(proba), len(FOUR_CLASSES)), dtype=proba.dtype)
    out[:, np.asarray(classes, dtype=int)] = proba
    return out


def encoding_cache_path(cut: str) -> Path:
    """Return the path of the cached D-HI train encoding for a cut."""
    return catch22_cache_dir(cut_dir(cut, DHI_KIND)) / ENCODING_CACHE_FILE


def shared_encoding(cut: str) -> tuple[dict[str, list], list[str]]:
    """Return category levels and metadata columns of the full D-HI train side.

    All training bases encode with the same levels, so their feature spaces match.
    The result is cached per cut.

    Returns
    -------
    levels : dict of str to list
        Category levels per categorical metadata column.
    meta_columns : list of str
        Metadata feature columns in order.
    """
    cache_path = encoding_cache_path(cut)
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        logger.info("encoding cache hit: %s (%d D-HI train rows)", cache_path, payload["n_rows"])
        return payload["levels"], payload["meta_columns"]

    path = cut_dir(cut, DHI_KIND) / f"{TRAIN_LABEL}.parquet"
    logger.info("encoding from full D-HI train: %s", path)
    frame = metadata_features(read_metadata_frame(path, None))
    levels = category_levels(frame)
    meta_columns = list(frame.columns)
    write_text_atomic(
        cache_path,
        json.dumps({"n_rows": len(frame), "meta_columns": meta_columns, "levels": levels}, indent=2, default=str),
    )
    logger.info(
        "encoding written: %s (%d metadata columns, %d categorical)", cache_path, len(meta_columns), len(levels)
    )
    return levels, meta_columns


def assert_shared_feature_space(
    features: pd.DataFrame, meta_columns: list[str], label: str, feature_space: str
) -> None:
    """Check that a feature frame has the expected catch22 or metadata columns.

    Parameters
    ----------
    features : DataFrame
        Feature frame of one split side.
    meta_columns : list of str
        Expected trailing metadata columns; unused for the catch22 space.
    label : str
        Prefix of the error message.
    feature_space : {"full", "catch22"}
        Feature space of the run.

    Raises
    ------
    AssertionError
        If the columns differ or the sample id column is part of the features.
    """
    if feature_space == FEATURE_SPACE_CATCH22:
        expected_names = get_catch22_feature_names(CHANNEL_COLUMNS)
        actual_names = list(features.columns)
        if actual_names != expected_names:
            differing = [
                f"{position}: {expected} != {actual}"
                for position, (expected, actual) in enumerate(zip(expected_names, actual_names))
                if expected != actual
            ]
            raise AssertionError(f"{label}: catch22 columns differ at {len(differing)} positions ({differing[:3]})")
    else:
        tail = list(features.columns[features.shape[1] - len(meta_columns) :])
        if tail != meta_columns:
            differing = [name for name in meta_columns if name not in tail]
            raise AssertionError(f"{label}: metadata columns differ, {len(differing)} missing ({differing[:5]})")
    if SAMPLE_ID_COLUMN in features.columns:
        raise AssertionError(f"{label}: {SAMPLE_ID_COLUMN} in feature space")


def assert_numeric_frame(features: pd.DataFrame, label: str) -> None:
    """Raise AssertionError if any feature column is not numeric."""
    offenders = [str(column) for column in features.columns if not pd.api.types.is_numeric_dtype(features[column])]
    if offenders:
        raise AssertionError(f"{label}: {len(offenders)} non-numeric columns after encoding: {offenders[:5]}")
