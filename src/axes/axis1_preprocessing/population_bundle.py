from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN
from lib.constants import TEST_SIZE
from lib.data_loading import N_TIMEPOINTS
from lib.logging_setup import get_logger
from lib.runlog import log_rss, malloc_trim
from lib.splits.frozen import make_frozen_split_point_aware
from lib.splits.split_bundle import (
    BUNDLE_SCHEMA_VERSION,
    POOLED_DATASET,
    SPLIT_META_FILE,
    SplitBundle,
    drop_channel_nan_rows,
    load_split_bundle,
    materialize_channels,
    resolve_point_column,
    save_split_bundle,
)

logger = get_logger(__name__)


def load_pooled_population(
    target_length: int = N_TIMEPOINTS,
    memmap_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, Path, pd.DataFrame]:
    import gc

    from sklearn.preprocessing import LabelEncoder

    from lib.splits.factory_data import TIMESERIES_PADDING, load_and_merge_datasets

    df = load_and_merge_datasets()
    log_rss("after load_and_merge_datasets")

    point_col = resolve_point_column(df)
    required = [TARGET_COLUMN, point_col, *CHANNEL_COLUMNS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Merged DataFrame missing required columns: {missing}")
    meta_cols = [c for c in df.columns if c not in CHANNEL_COLUMNS]
    df = df[[*meta_cols, *CHANNEL_COLUMNS]].reset_index(drop=True)
    gc.collect()
    log_rss(f"after keep {len(meta_cols)} meta + {len(CHANNEL_COLUMNS)} channel cols")

    df = drop_channel_nan_rows(df, CHANNEL_COLUMNS)
    gc.collect()
    log_rss("after drop_channel_nan_rows")

    y_raw = df[TARGET_COLUMN].astype(str).to_numpy()
    point = df[point_col].to_numpy().astype(str)
    gc.collect()
    log_rss("after extracting y_raw + point")

    if memmap_dir is None:
        memmap_dir = Path(os.environ.get("TMPDIR", "/var/tmp"))
    memmap_path = Path(memmap_dir) / f"axis1_X_{os.getpid()}.dat"

    pre_pad = {col: int(TIMESERIES_PADDING.get(col, {}).get("pre", 0)) for col in CHANNEL_COLUMNS}
    X = materialize_channels(df, CHANNEL_COLUMNS, target_length, pre_pad, memmap_path)
    gc.collect()
    malloc_trim()
    meta_df = df.reset_index(drop=True)
    log_rss("after X materialised, channels popped, malloc_trim")

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    logger.info(
        "Population %s: %d welds, %d classes (%s), %d unique points, X shape=%s",
        POOLED_DATASET,
        len(y),
        len(le.classes_),
        list(le.classes_),
        len(np.unique(point)),
        X.shape,
    )
    return X, y, point, le.classes_, POOLED_DATASET, memmap_path, meta_df


def merge_axis1_axis2_population(
    dataset_cfg: dict[str, Any],
    memmap_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, Path, pd.DataFrame]:
    name = dataset_cfg.get("name")
    if name != POOLED_DATASET:
        raise ValueError(f"Unknown dataset {name!r}; only {POOLED_DATASET!r} is supported")
    return load_pooled_population(memmap_dir=memmap_dir)


def get_or_create_split_bundle(
    dataset_cfg: dict[str, Any],
    split_dir: Path,
    seed: int,
) -> SplitBundle:
    if (split_dir / SPLIT_META_FILE).exists():
        cached_meta = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))
        if cached_meta.get("bundle_schema_version", 1) >= BUNDLE_SCHEMA_VERSION:
            return load_split_bundle(split_dir)
        logger.info(
            "Split bundle at %s is schema v%s < v%d; rebuilding to add factory + metadata",
            split_dir,
            cached_meta.get("bundle_schema_version", 1),
            BUNDLE_SCHEMA_VERSION,
        )

    import gc

    split_dir.mkdir(parents=True, exist_ok=True)
    X, y, point, classes_raw, name, memmap_path, meta_df = merge_axis1_axis2_population(
        dataset_cfg, memmap_dir=split_dir
    )
    log_rss("after merge_axis1_axis2_population")

    train_idx, test_idx, meta = make_frozen_split_point_aware(y, point, test_size=TEST_SIZE, random_state=seed)
    logger.info(
        "Created point-aware split: train=%d, test=%d, orphan_test_points=%d",
        len(train_idx),
        len(test_idx),
        meta["n_orphan_test_points"],
    )
    X_train = np.asarray(X[train_idx])
    log_rss("after materialise X_train")
    X_test = np.asarray(X[test_idx])
    log_rss("after materialise X_test")
    del X
    gc.collect()
    malloc_trim()
    if memmap_path is not None and memmap_path.exists():
        try:
            memmap_path.unlink()
            logger.info("Deleted X memmap temp %s", memmap_path)
        except OSError as exc:
            logger.warning("Could not delete memmap temp %s: %s", memmap_path, exc)
    log_rss("after releasing memmap")
    meta_train = meta_df.iloc[train_idx].reset_index(drop=True) if meta_df is not None else None
    meta_test = meta_df.iloc[test_idx].reset_index(drop=True) if meta_df is not None else None
    bundle = SplitBundle(
        dataset_name=name,
        X_train=X_train,
        y_train=y[train_idx],
        point_train=point[train_idx],
        train_idx=train_idx,
        X_test=X_test,
        y_test=y[test_idx],
        point_test=point[test_idx],
        test_idx=test_idx,
        classes_raw=classes_raw,
        meta_train=meta_train,
        meta_test=meta_test,
    )
    save_split_bundle(split_dir, bundle, meta)
    return bundle
