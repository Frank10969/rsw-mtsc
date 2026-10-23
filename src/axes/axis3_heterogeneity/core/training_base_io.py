from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix

from axes.axis2_architecture_scaling.core.cell import MANIFEST_PACKAGES, write_metrics
from axes.axis2_architecture_scaling.core.cell_layout import MANIFEST_FILE
from axes.axis2_architecture_scaling.core.tabpfn_cell import TABPFN_ICL_ARTIFACT_FILE
from axes.axis3_heterogeneity.core.artifact_layout import (
    CLASS_TAGS,
    PREDICTIONS_FILE,
    PREDICTIONS_TRAIN_FILE,
    TRUE_COLUMN,
    proba_column,
)
from axes.axis3_heterogeneity.core.base_features import manifest_positions, positions_for_ids, subsample_positions
from axes.system_info import git_revision, package_versions
from lib import paths
from lib.constants import SAMPLE_ID_COLUMN
from lib.io import write_text_atomic
from lib.logging_setup import get_logger
from lib.splits.axis3 import (
    FOUR_CLASSES,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    SPLITS_KIND,
    TEST_LABEL,
    TRAIN_LABEL,
    cut_dir,
)
from lib.splits.axis3.layout import DHI_KIND, DM_KIND, POOLS_KIND

logger = get_logger(__name__)

TABPFN_ESTIMATOR = "tabpfn"
MAJORITY_ESTIMATOR = "baseline_majority"

BASELINE_CONTEXT_FILE = "baseline_context.npz"

DHI_ID = "dhi"
DM_PREFIX = "dm"
DLO_PREFIX = "dlo"

BASE_FAILURE_ERRORS = (OSError, ValueError, KeyError, RuntimeError)

DIGEST_LENGTH = 8


class TrainingBase(NamedTuple):
    level: str
    material: str | None = None
    thickness_bin: str | None = None


def training_base_id(base: TrainingBase) -> str:
    if base.level == LEVEL_DHI:
        return DHI_ID
    if base.level == LEVEL_DM:
        return f"{DM_PREFIX}_{base.material}"
    return f"{DLO_PREFIX}_{base.material}_{base.thickness_bin}"


def base_split_path(base: TrainingBase, split: str, cut: str) -> Path:
    if base.level == LEVEL_DHI:
        return cut_dir(cut, DHI_KIND) / f"{split}.parquet"
    if base.level == LEVEL_DM:
        return cut_dir(cut, DM_KIND) / f"{base.material}_{split}.parquet"
    return cut_dir(cut, POOLS_KIND) / f"pool_{base.material}_{base.thickness_bin}.parquet"


def base_manifest_path(base: TrainingBase, split: str, cut: str) -> Path:
    stem = {
        LEVEL_DHI: f"manifest_{DHI_ID}",
        LEVEL_DM: f"manifest_{DM_PREFIX}_{base.material}",
        LEVEL_DLO: f"manifest_{base.material}_{base.thickness_bin}",
    }[base.level]
    return cut_dir(cut, SPLITS_KIND) / f"{stem}_{split}.parquet"


def sample_ids_digest(sample_ids: Iterable[str]) -> str:
    joined = "\n".join(sorted(sample_ids)).encode()
    return hashlib.sha256(joined).hexdigest()[:DIGEST_LENGTH]


def manifest_side_positions(base: TrainingBase, split: str, cut: str) -> np.ndarray | None:
    path = base_split_path(base, split, cut)
    manifest_path = base_manifest_path(base, split, cut)
    if base.level == LEVEL_DLO:
        return manifest_positions(path, manifest_path)
    n_total = pq.ParquetFile(path).metadata.num_rows
    n_manifest = pq.ParquetFile(manifest_path).metadata.num_rows
    if n_total != n_manifest:
        raise ValueError(f"{path.name}: {n_total} rows, {manifest_path.name}: {n_manifest}")
    return None


class SideRows(NamedTuple):
    path: Path
    keep: np.ndarray | None
    n_total: int
    subsampled: bool
    ids_digest: str | None


def select_side_rows(
    base: TrainingBase, split: str, cut: str, n_rows: int | None, seed: int, restrict_ids: set[str] | None
) -> SideRows:
    path = base_split_path(base, split, cut)
    n_total = pq.ParquetFile(path).metadata.num_rows
    if restrict_ids is not None:
        return SideRows(path, positions_for_ids(path, restrict_ids), n_total, True, sample_ids_digest(restrict_ids))

    keep = manifest_side_positions(base, split, cut)
    selection = subsample_positions(keep, n_total, n_rows, seed)
    return SideRows(path, selection, n_total, selection is not keep, None)


def class_counts(codes: np.ndarray) -> dict[str, int]:
    return {name: int((codes == index).sum()) for index, name in enumerate(FOUR_CLASSES)}


def confusion_metrics(
    y_test: np.ndarray, y_pred: np.ndarray, classes: Sequence[str] = tuple(FOUR_CLASSES)
) -> dict[str, Any]:
    from axes.axis3_heterogeneity.core.evaluate import CLASS_INDICES, class_indices, metrics_record

    matrix = confusion_matrix(y_test, y_pred, labels=CLASS_INDICES)
    per_class = metrics_record(matrix, indices=CLASS_INDICES)
    tree = metrics_record(matrix, indices=class_indices(classes))
    return {
        "class_order": list(FOUR_CLASSES),
        "confusion_matrix": matrix.tolist(),
        "test_class_counts": class_counts(y_test),
        "recall_per_class": {name: per_class[f"recall_{tag}"] for name, tag in zip(FOUR_CLASSES, CLASS_TAGS)},
        "f1_per_class": {name: per_class[f"f1_{tag}"] for name, tag in zip(FOUR_CLASSES, CLASS_TAGS)},
        **{key: value for key, value in tree.items() if key != "n_test" and not key.endswith(tuple(CLASS_TAGS))},
    }


def predictions_frame(
    sample_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            SAMPLE_ID_COLUMN: sample_ids,
            TRUE_COLUMN: y_true,
            "y_pred": y_pred,
            **{proba_column(name): proba[:, i] for i, name in enumerate(FOUR_CLASSES)},
        }
    )


def build_training_base_manifest(
    base: TrainingBase,
    cut: str,
    feature_space: str,
    seed: int,
    fit_mode: str | None,
    config: dict[str, Any],
    classes: Sequence[str] = tuple(FOUR_CLASSES),
    estimator: str = TABPFN_ESTIMATOR,
) -> dict:
    return {
        "training_base": training_base_id(base),
        "level": base.level,
        "cut": cut,
        "feature_space": feature_space,
        "classes": list(classes),
        "seed": int(seed),
        **({"fit_mode": fit_mode} if estimator == TABPFN_ESTIMATOR else {"estimator": estimator}),
        "config": config,
        "train_path": os.path.relpath(base_split_path(base, TRAIN_LABEL, cut), paths.data_dir()),
        "test_path": os.path.relpath(base_split_path(base, TEST_LABEL, cut), paths.data_dir()),
        "train_manifest": os.path.relpath(base_manifest_path(base, TRAIN_LABEL, cut), paths.data_dir()),
        "test_manifest": os.path.relpath(base_manifest_path(base, TEST_LABEL, cut), paths.data_dir()),
        "packages": package_versions(MANIFEST_PACKAGES),
        **git_revision(),
        "timestamp": datetime.now(UTC).isoformat(),
    }


def write_training_base_artifacts(
    out_dir: Path,
    predictions: pd.DataFrame,
    manifest: dict[str, Any],
    metrics: dict[str, Any],
    context: tuple[pd.DataFrame, np.ndarray] | None = None,
    predictions_train: pd.DataFrame | None = None,
    context_file: str = TABPFN_ICL_ARTIFACT_FILE,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(out_dir / PREDICTIONS_FILE, index=False)
    if predictions_train is not None:
        predictions_train.to_parquet(out_dir / PREDICTIONS_TRAIN_FILE, index=False)
    if context is not None:
        X_train, y_train = context
        np.savez_compressed(
            out_dir / context_file,
            X=X_train.to_numpy(),
            y=y_train,
            columns=np.array(X_train.columns, dtype=object),
        )
    write_text_atomic(out_dir / MANIFEST_FILE, json.dumps(manifest, indent=2))
    write_metrics(out_dir, metrics)
    logger.info("outputs written: %s", out_dir)
