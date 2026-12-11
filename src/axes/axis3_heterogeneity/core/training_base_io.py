"""Training base identity, row selection, metrics and output writing."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix

from axes.axis3_heterogeneity.core.artifact_layout import (
    CLASS_INDICES,
    MANIFEST_FILE,
    PREDICTIONS_FILE,
    PREDICTIONS_TRAIN_FILE,
    TRUE_COLUMN,
    class_indices,
    proba_column,
    restrict_to_classes,
    scores_from_counts,
)
from axes.axis3_heterogeneity.core.base_features import manifest_positions, positions_for_ids, subsample_positions
from axes.system_info import MANIFEST_PACKAGES, git_revision, package_versions
from lib import paths
from lib.constants import MAJORITY_ESTIMATOR as MAJORITY_ESTIMATOR
from lib.constants import SAMPLE_ID_COLUMN
from lib.io import write_metrics, write_text_atomic
from lib.logging_setup import get_logger
from lib.runlog import now_iso
from lib.splits.axis3 import (
    FOUR_CLASSES,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    MATERIAL_GROUP_COL,
    SPLITS_KIND,
    TEST_LABEL,
    TRAIN_LABEL,
    cut_dir,
)
from lib.splits.axis3.layout import DHI_KIND, DM_KIND, POOLS_KIND
from models.tabpfn.models import TABPFN_ICL_ARTIFACT_FILE

logger = get_logger(__name__)

TABPFN_ESTIMATOR = "tabpfn"

BASELINE_CONTEXT_FILE = "baseline_context.npz"

DHI_ID = "dhi"
DM_PREFIX = "dm"
DLO_PREFIX = "dlo"

BASE_FAILURE_ERRORS = (OSError, ValueError, KeyError, RuntimeError)

DIGEST_LENGTH = 8


class TrainingBase(NamedTuple):
    """One training base of the heterogeneity hierarchy.

    A training base is the train and test data of one heterogeneity level. D-HI pools all material
    groups, D-M holds one material group and D-LO one material group within one thickness bin.

    Attributes
    ----------
    level : {"D-HI", "D-M", "D-LO"}
        Heterogeneity level.
    material : str, default=None
        Material group. None for D-HI.
    thickness_bin : str, default=None
        Thickness bin. None except for D-LO.
    """

    level: str
    material: str | None = None
    thickness_bin: str | None = None


def training_base_id(base: TrainingBase) -> str:
    """Return the training base id.

    Ids are ``dhi``, ``dm_<material>`` and ``dlo_<material>_<bin>``.
    """
    if base.level == LEVEL_DHI:
        return DHI_ID
    if base.level == LEVEL_DM:
        return f"{DM_PREFIX}_{base.material}"
    return f"{DLO_PREFIX}_{base.material}_{base.thickness_bin}"


def base_identity(base: TrainingBase) -> dict[str, str | None]:
    """Return the columns that name a training base in a result record."""
    return {
        "training_base": training_base_id(base),
        "level": base.level,
        MATERIAL_GROUP_COL: base.material,
        "thickness_bin": base.thickness_bin,
    }


def base_split_path(base: TrainingBase, split: str, cut: str) -> Path:
    """Return the parquet file holding the given split side of a training base.

    A D-LO base reads train and test rows from the same pool file, and its split manifests pick the
    rows of each side. D-HI and D-M bases have one file per side.
    """
    if base.level == LEVEL_DHI:
        return cut_dir(cut, DHI_KIND) / f"{split}.parquet"
    if base.level == LEVEL_DM:
        return cut_dir(cut, DM_KIND) / f"{base.material}_{split}.parquet"
    return cut_dir(cut, POOLS_KIND) / f"pool_{base.material}_{base.thickness_bin}.parquet"


def base_manifest_path(base: TrainingBase, split: str, cut: str) -> Path:
    """Return the manifest file listing the sample ids of a split side."""
    stem = {
        LEVEL_DHI: f"manifest_{DHI_ID}",
        LEVEL_DM: f"manifest_{DM_PREFIX}_{base.material}",
        LEVEL_DLO: f"manifest_{base.material}_{base.thickness_bin}",
    }[base.level]
    return cut_dir(cut, SPLITS_KIND) / f"{stem}_{split}.parquet"


def sample_ids_digest(sample_ids: Iterable[str]) -> str:
    """Return a short order-independent SHA-256 digest of sample ids."""
    joined = "\n".join(sorted(sample_ids)).encode()
    return hashlib.sha256(joined).hexdigest()[:DIGEST_LENGTH]


def manifest_side_positions(base: TrainingBase, split: str, cut: str) -> np.ndarray | None:
    """Return manifest row positions for D-LO, None for D-HI and D-M.

    A split manifest is a parquet file that lists the sample ids of one split side.

    Raises
    ------
    ValueError
        If a D-HI or D-M split file and its manifest differ in row count.
    """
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
    """Rows selected from one split side.

    Attributes
    ----------
    path : Path
        Source parquet file.
    keep : ndarray of int or None
        Selected row positions. None selects all rows.
    n_total : int
        Row count of the source file.
    subsampled : bool
        Whether the selection is a subsample or a sample id restriction.
    ids_digest : str or None
        Digest of the restricting sample ids. None without restriction.
    """

    path: Path
    keep: np.ndarray | None
    n_total: int
    subsampled: bool
    ids_digest: str | None


def select_side_rows(
    base: TrainingBase, split: str, cut: str, n_rows: int | None, seed: int, restrict_ids: set[str] | None
) -> SideRows:
    """Select the rows of one split side of a training base.

    Parameters
    ----------
    base : TrainingBase
        Training base.
    split : {"train", "test"}
        Split side.
    cut : str
        Thickness cut, a key of ``CUTS``.
    n_rows : int or None
        Size of a random subsample. None keeps all manifest rows.
    seed : int
        Seed of the subsample.
    restrict_ids : set of str or None
        Keep exactly these sample ids, ignoring the manifest and ``n_rows``. None applies no restriction.

    Returns
    -------
    SideRows
    """
    path = base_split_path(base, split, cut)
    n_total = pq.ParquetFile(path).metadata.num_rows
    if restrict_ids is not None:
        return SideRows(path, positions_for_ids(path, restrict_ids), n_total, True, sample_ids_digest(restrict_ids))

    keep = manifest_side_positions(base, split, cut)
    selection = subsample_positions(keep, n_total, n_rows, seed)
    return SideRows(path, selection, n_total, selection is not keep, None)


def class_counts(codes: np.ndarray) -> dict[str, int]:
    """Count integer class codes per name in ``FOUR_CLASSES``."""
    return {name: int((codes == index).sum()) for index, name in enumerate(FOUR_CLASSES)}


def confusion_metrics(
    y_test: np.ndarray, y_pred: np.ndarray, classes: Sequence[str] = tuple(FOUR_CLASSES)
) -> dict[str, Any]:
    """Return the confusion matrix and test metrics over the given classes.

    Parameters
    ----------
    y_test : ndarray of shape (n_test,)
        True class codes.
    y_pred : ndarray of shape (n_test,)
        Predicted class codes.
    classes : sequence of str, default=FOUR_CLASSES
        Classes of the run. Aggregate metrics use only these rows and columns.

    Returns
    -------
    dict
        Confusion matrix, test class counts, recall and F1 per class over all classes,
        and aggregate metrics such as balanced accuracy, macro F1 and MCC over ``classes``.
    """
    matrix = confusion_matrix(y_test, y_pred, labels=CLASS_INDICES)
    # per-class values cover all four classes
    # aggregates cover only the classes of the run
    all_classes = scores_from_counts(matrix)
    kept_classes = scores_from_counts(restrict_to_classes(matrix, class_indices(classes)))
    return {
        "class_order": list(FOUR_CLASSES),
        "confusion_matrix": matrix.tolist(),
        "test_class_counts": class_counts(y_test),
        "recall_per_class": {name: float(all_classes.recall[index]) for index, name in enumerate(FOUR_CLASSES)},
        "f1_per_class": {name: float(all_classes.f1[index]) for index, name in enumerate(FOUR_CLASSES)},
        **kept_classes.aggregate,
    }


def predictions_frame(
    sample_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray
) -> pd.DataFrame:
    """Build the table of true, predicted and per-class probability columns."""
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
    """Return the manifest of one training base run.

    The run manifest records the inputs, package versions and git revision of one base run.
    Paths are relative to the data folder. TabPFN runs record ``fit_mode``, baselines record ``estimator``.
    """
    data_dir = paths.data_dir()

    def relative(path: Path) -> str:
        return os.path.relpath(path, data_dir)

    run_detail = {"fit_mode": fit_mode} if estimator == TABPFN_ESTIMATOR else {"estimator": estimator}
    return {
        "training_base": training_base_id(base),
        "level": base.level,
        "cut": cut,
        "feature_space": feature_space,
        "classes": list(classes),
        "seed": int(seed),
        **run_detail,
        "config": config,
        "train_path": relative(base_split_path(base, TRAIN_LABEL, cut)),
        "test_path": relative(base_split_path(base, TEST_LABEL, cut)),
        "train_manifest": relative(base_manifest_path(base, TRAIN_LABEL, cut)),
        "test_manifest": relative(base_manifest_path(base, TEST_LABEL, cut)),
        "packages": package_versions(MANIFEST_PACKAGES),
        **git_revision(),
        "timestamp": now_iso(),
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
    """Write predictions, train context, manifest and metrics of one base.

    Parameters
    ----------
    out_dir : Path
        Output folder. Created if missing.
    predictions : DataFrame
        Test predictions.
    manifest : dict
        Manifest written as JSON.
    metrics : dict
        Metrics written to the metrics file.
    context : tuple of (DataFrame, ndarray), default=None
        Train features and labels saved as a compressed npz. None skips the file.
    predictions_train : DataFrame, default=None
        Train side predictions. None skips the file.
    context_file : str, default=TABPFN_ICL_ARTIFACT_FILE
        File name of the train context.
    """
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
