"""Pooled evaluation and paired comparisons of axis 3 predictions."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import confusion_matrix

from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE
from axes.axis3_heterogeneity.core.artifact_layout import (
    ALL_MATERIALS,
    CLASS_TAGS,
    COMPARISON_METRICS,
    COMPARISON_TABLE,
    CONFUSION_TABLE,
    DLO_CRITICAL_ERROR_TABLE,
    LEVEL_ORDER,
    LEVEL_SCOPE,
    LEVEL_TABLE,
    MODEL_SCOPE,
    MODEL_TABLE,
    PREDICTIONS_FILE,
    PREDICTIONS_TRAIN_FILE,
    RUN_CLASS_COMPARISON_TABLE,
    RUN_COMPARISON_SUBDIR,
    RUN_COMPARISON_SUMMARY_FILE,
    RUN_LEVEL_COMPARISON_TABLE,
    RUN_MODEL_DELTA_TABLE,
    TRUE_COLUMN,
    manifest_classes,
    proba_column,
    resolve_pooled_dir,
)
from axes.axis3_heterogeneity.core.training_base import all_bases, parse_training_base_id
from axes.axis3_heterogeneity.core.training_base_io import training_base_id
from axes.system_info import git_revision
from lib.constants import SAMPLE_ID_COLUMN
from lib.evaluation.metrics import (
    aggregate_metrics_from_confusion_matrix,
    class_averaged_brier,
    classwise_ece,
    metrics_from_confusion_matrix,
)
from lib.evaluation.stats import InferenceSettings, paired_bootstrap_difference
from lib.io import serialize, write_text_atomic
from lib.logging_setup import get_logger
from lib.splits.axis3 import (
    CRITICAL_ERROR_LABEL,
    FOUR_CLASSES,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    MATERIAL_GROUP_COL,
)

logger = get_logger(__name__)

LOG_FILE = "evaluate.log"
SUMMARY_FILE = "summary.json"

TABLE_NAMES = (MODEL_TABLE, LEVEL_TABLE, CONFUSION_TABLE, COMPARISON_TABLE, DLO_CRITICAL_ERROR_TABLE)

CLASS_INDICES = np.arange(len(FOUR_CLASSES))
CRITICAL_ERROR_INDEX = FOUR_CLASSES.index(CRITICAL_ERROR_LABEL)

LEVEL_PAIRS = ((LEVEL_DHI, LEVEL_DM), (LEVEL_DHI, LEVEL_DLO), (LEVEL_DM, LEVEL_DLO))

PREDICTED_COLUMN = "y_pred"

GENERALIZATION_GAP_METRICS = COMPARISON_METRICS


def proba_columns() -> list[str]:
    """Return the probability column names in class order."""
    return [proba_column(name) for name in FOUR_CLASSES]


def tree_classes(run_dir: Path, names: Sequence[str]) -> tuple[str, ...]:
    """Return the classes the run was trained on, read from its manifests."""
    return manifest_classes(run_dir, names, FOUR_CLASSES)


def class_indices(classes: Sequence[str]) -> NDArray[np.intp]:
    """Return the positions of ``classes`` in ``FOUR_CLASSES``."""
    return np.array([FOUR_CLASSES.index(name) for name in classes], dtype=np.intp)


def restrict_to_classes(cm: ArrayLike, indices: NDArray[np.intp]) -> NDArray[np.int64]:
    """Return the confusion submatrix over the given class indices."""
    return np.asarray(cm)[np.ix_(indices, indices)]


def confusion_from_predictions(frame: pd.DataFrame) -> NDArray[np.int64]:
    """Return the all-class confusion matrix of a prediction table, rows true."""
    return confusion_matrix(frame[TRUE_COLUMN], frame[PREDICTED_COLUMN], labels=CLASS_INDICES)


def pool_confusions(matrices: Sequence[ArrayLike]) -> NDArray[np.int64]:
    """Sum confusion matrices element-wise."""
    return np.sum(np.asarray(matrices, dtype=np.int64), axis=0)


def assert_pooled_equals_concatenated(frames: Sequence[pd.DataFrame], pooled: ArrayLike, label: str) -> None:
    """Raise ValueError if the pooled matrix differs from that of all rows."""
    direct = confusion_from_predictions(pd.concat(frames, ignore_index=True))
    if not np.array_equal(np.asarray(pooled), direct):
        raise ValueError(f"{label}: pooled matrix != matrix of the concatenated predictions")


class CountScores(NamedTuple):
    """Aggregate metrics and per-class F1, precision and recall of one matrix."""

    aggregate: dict[str, float]
    f1: NDArray[np.float64]
    precision: NDArray[np.float64]
    recall: NDArray[np.float64]


def scores_from_counts(cm: ArrayLike) -> CountScores:
    """Compute aggregate and per-class scores from a confusion matrix."""
    f1, precision, recall = metrics_from_confusion_matrix(cm)
    return CountScores(aggregate_metrics_from_confusion_matrix(cm), f1, precision, recall)


def metrics_record(cm: ArrayLike, indices: NDArray[np.intp] = CLASS_INDICES) -> dict[str, Any]:
    """Return aggregate and per-class metrics of a confusion matrix.

    Parameters
    ----------
    cm : array-like of shape (n_classes, n_classes)
        Confusion matrix over ``FOUR_CLASSES``, rows true, columns predicted.
    indices : ndarray of int, default=CLASS_INDICES
        Classes kept before scoring.

    Returns
    -------
    dict
        ``n_test``, the aggregate metrics, and recall, precision, F1 and support per class tag.
        Classes outside ``indices`` get None.
    """
    matrix = restrict_to_classes(cm, indices)
    scores = scores_from_counts(matrix)
    f1, precision, recall = scores.f1, scores.precision, scores.recall
    support = matrix.sum(axis=1)
    record: dict[str, Any] = {"n_test": int(matrix.sum()), **scores.aggregate}
    positions = {int(index): position for position, index in enumerate(indices)}
    for index, tag in enumerate(CLASS_TAGS):
        position = positions.get(index)
        if position is None:
            record.update(dict.fromkeys((f"recall_{tag}", f"precision_{tag}", f"f1_{tag}", f"support_{tag}")))
            continue
        record[f"recall_{tag}"] = float(recall[position])
        record[f"precision_{tag}"] = float(precision[position])
        record[f"f1_{tag}"] = float(f1[position])
        record[f"support_{tag}"] = int(support[position])
    return record


def dlo_critical_error_table(
    confusions: dict[str, NDArray[np.int64]],
    indices: NDArray[np.intp] = CLASS_INDICES,
) -> pd.DataFrame:
    """Return the Critical Error recall of each D-LO training base.

    Empty if the run dropped Critical Error.
    """
    if CRITICAL_ERROR_INDEX not in indices:
        logger.info("classes without %s: empty D-LO table", CRITICAL_ERROR_LABEL)
        return pd.DataFrame()
    records = []
    for name, matrix in confusions.items():
        base = parse_training_base_id(name)
        if base.level != LEVEL_DLO:
            continue
        n_test = int(matrix[CRITICAL_ERROR_INDEX].sum())
        hits = int(matrix[CRITICAL_ERROR_INDEX, CRITICAL_ERROR_INDEX])
        records.append(
            {
                "training_base": name,
                MATERIAL_GROUP_COL: base.material,
                "thickness_bin": base.thickness_bin,
                "true_class": CRITICAL_ERROR_LABEL,
                "n_test": n_test,
                "hits": hits,
                "recall": hits / n_test if n_test else None,
            }
        )
    records.sort(key=lambda record: (record[MATERIAL_GROUP_COL], record["thickness_bin"]))
    return pd.DataFrame(records)


def calibration_record(frame: pd.DataFrame) -> dict[str, float]:
    """Return class-wise ECE and class-averaged Brier score of a prediction table."""
    y_true = frame[TRUE_COLUMN].to_numpy()
    proba = frame[proba_columns()].to_numpy(dtype=float)
    return {
        "classwise_ece": classwise_ece(y_true, proba),
        "class_averaged_brier": class_averaged_brier(y_true, proba),
    }


def pooled_balanced_accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Return balanced accuracy computed from the all-class confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_INDICES)
    return scores_from_counts(matrix).aggregate["balanced_accuracy"]


def class_recall(y_true: ArrayLike, y_pred: ArrayLike, class_index: int) -> float:
    """Return the recall of one class from the all-class confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_INDICES)
    return float(scores_from_counts(matrix).recall[class_index])


def paired_record(
    y_true: ArrayLike,
    y_pred_a: ArrayLike,
    y_pred_b: ArrayLike,
    score: Callable[[ArrayLike, ArrayLike], float],
    metric: str,
    inference: InferenceSettings,
) -> dict[str, Any]:
    """Score two paired predictions and bootstrap the difference of the scores.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class codes.
    y_pred_a, y_pred_b : array-like of shape (n_samples,)
        Predictions of side a and side b for the same samples.
    score : callable
        ``score(y_true, y_pred)`` returning a float.
    metric : str
        Metric name used in the record keys.
    inference : InferenceSettings
        Alpha, bootstrap resamples and seed.

    Returns
    -------
    dict
        Scores of both sides, ``delta_<metric>`` as a minus b, percentile confidence bounds and standard error.
    """

    def delta(truth: ArrayLike, pred_a: ArrayLike, pred_b: ArrayLike) -> float:
        return score(truth, pred_a) - score(truth, pred_b)

    bootstrap = paired_bootstrap_difference(
        (y_true, y_pred_a, y_pred_b), delta, inference.alpha, inference.n_resamples, seed=inference.seed
    )
    return {
        "n_paired": len(np.asarray(y_true)),
        f"{metric}_a": score(y_true, y_pred_a),
        f"{metric}_b": score(y_true, y_pred_b),
        f"delta_{metric}": bootstrap["difference"],
        "delta_ci_low": bootstrap["ci_low"],
        "delta_ci_high": bootstrap["ci_high"],
        "delta_standard_error": bootstrap["standard_error"],
        "n_resamples": bootstrap["n_resamples"],
    }


def read_sorted_predictions(path: Path) -> pd.DataFrame:
    """Read a prediction table sorted by sample id.

    Parameters
    ----------
    path : Path
        Parquet file with one prediction row per sample.

    Returns
    -------
    DataFrame
        Predictions sorted by sample id with a fresh index.
    """
    return pd.read_parquet(path).sort_values(SAMPLE_ID_COLUMN, ignore_index=True)


def load_predictions(run_dir: Path) -> dict[str, pd.DataFrame]:
    """Load test predictions of all training bases with complete outputs.

    Raises
    ------
    FileNotFoundError
        If no training base in ``run_dir`` has complete outputs.
    """
    frames: dict[str, pd.DataFrame] = {}
    for base in all_bases():
        name = training_base_id(base)
        training_base_dir = run_dir / name
        metrics_path, predictions_path = training_base_dir / METRICS_FILE, training_base_dir / PREDICTIONS_FILE
        if not metrics_path.exists() or not predictions_path.exists():
            logger.info("%s: incomplete outputs in %s, skip", name, training_base_dir)
            continue
        frames[name] = read_sorted_predictions(predictions_path)
    if not frames:
        raise FileNotFoundError(f"no complete training base outputs in {run_dir}")
    logger.info("predictions loaded: %d training bases (%s)", len(frames), ", ".join(frames))
    return frames


def load_predictions_train(run_dir: Path, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Load train predictions of the given training bases where present."""
    frames_train: dict[str, pd.DataFrame] = {}
    for name in frames:
        path = run_dir / name / PREDICTIONS_TRAIN_FILE
        if not path.exists():
            logger.warning("%s: no %s, train side empty", name, PREDICTIONS_TRAIN_FILE)
            continue
        frames_train[name] = read_sorted_predictions(path)
    logger.info("train predictions loaded: %d of %d training bases", len(frames_train), len(frames))
    return frames_train


def names_at_level(frames: dict[str, pd.DataFrame], level: str) -> list[str]:
    """Return the training base ids of ``frames`` at ``level``, in input order.

    Parameters
    ----------
    frames : dict of str to DataFrame
        Predictions keyed by training base id.
    level : {"D-HI", "D-M", "D-LO"}
        Heterogeneity level to select.

    Returns
    -------
    list of str
        Training base ids at ``level``.
    """
    return [name for name in frames if parse_training_base_id(name).level == level]


def assert_bottom_up_train_ids(frames_train: dict[str, pd.DataFrame]) -> None:
    """Check that the D-HI train side equals the union of all D-LO train sides.

    The check runs only when D-HI and every D-LO base have train predictions.

    Raises
    ------
    ValueError
        If the sample id sets differ.
    """
    dlo_names = names_at_level(frames_train, LEVEL_DLO)
    dhi_names = names_at_level(frames_train, LEVEL_DHI)
    expected_dlo = sum(1 for base in all_bases() if base.level == LEVEL_DLO)
    if not dhi_names or len(dlo_names) < expected_dlo:
        return
    dhi_ids = set(frames_train[dhi_names[0]][SAMPLE_ID_COLUMN])
    union_dlo_ids: set = set().union(*(set(frames_train[name][SAMPLE_ID_COLUMN]) for name in dlo_names))
    missing, extra = union_dlo_ids - dhi_ids, dhi_ids - union_dlo_ids
    if missing or extra:
        raise ValueError(
            f"D-HI train side != union of D-LO train sides: {len(missing)} sample_ids missing in D-HI, "
            f"{len(extra)} extra"
        )


def material_by_sample(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """Map sample id to material group from the D-M and D-LO prediction tables.

    Raises
    ------
    ValueError
        If a sample id appears under several material groups.
    """
    pairs = []
    for name, frame in frames.items():
        base = parse_training_base_id(name)
        if base.material is not None:
            pairs.append(pd.DataFrame({SAMPLE_ID_COLUMN: frame[SAMPLE_ID_COLUMN], MATERIAL_GROUP_COL: base.material}))
    if not pairs:
        logger.info("no D-M/D-LO outputs: no material rows")
        return pd.Series(dtype=object, name=MATERIAL_GROUP_COL)
    mapping = pd.concat(pairs, ignore_index=True).drop_duplicates()
    conflicting = mapping[mapping[SAMPLE_ID_COLUMN].duplicated()]
    if not conflicting.empty:
        raise ValueError(f"{len(conflicting)} sample_ids in several material groups")
    return mapping.set_index(SAMPLE_ID_COLUMN)[MATERIAL_GROUP_COL]


def group_sort_key(key: tuple[str, str]) -> tuple[int, int, str]:
    """Order (level, material) keys by level, ``all`` before single materials."""
    level, material = key
    return LEVEL_ORDER.index(level), 0 if material == ALL_MATERIALS else 1, material


def partition_frames(
    frames: dict[str, pd.DataFrame], materials: pd.Series
) -> dict[tuple[str, str], list[pd.DataFrame]]:
    """Group prediction tables by (level, material) for pooling.

    Each table goes to its level with material ``all`` and, split by sample material, to one group per material.
    """
    groups: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for name, frame in frames.items():
        level = parse_training_base_id(name).level
        groups.setdefault((level, ALL_MATERIALS), []).append(frame)
        if materials.empty:
            continue
        for material, slice_frame in frame.groupby(frame[SAMPLE_ID_COLUMN].map(materials), sort=True):
            groups.setdefault((level, str(material)), []).append(slice_frame)
    return {key: groups[key] for key in sorted(groups, key=group_sort_key)}


def level_frames(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Concatenate the prediction tables of each level, in level order."""
    by_level: dict[str, list[pd.DataFrame]] = {}
    for name, frame in frames.items():
        by_level.setdefault(parse_training_base_id(name).level, []).append(frame)
    return {level: pd.concat(by_level[level], ignore_index=True) for level in LEVEL_ORDER if level in by_level}


def pooled_confusions(groups: dict[tuple[str, str], list[pd.DataFrame]]) -> dict[tuple[str, str], NDArray[np.int64]]:
    """Sum the confusion matrices of each group and check the sums."""
    pooled: dict[tuple[str, str], NDArray[np.int64]] = {}
    for key, parts in groups.items():
        matrix = pool_confusions([confusion_from_predictions(part) for part in parts])
        assert_pooled_equals_concatenated(parts, matrix, f"{key[0]}/{key[1]}")
        pooled[key] = matrix
    return pooled


def complete_pooled_train(
    frames_train: dict[str, pd.DataFrame], groups: dict[tuple[str, str], list[pd.DataFrame]]
) -> dict[tuple[str, str], NDArray[np.int64]]:
    """Return pooled train matrices of groups with a complete train side."""
    if not frames_train:
        return {}
    groups_train = partition_frames(frames_train, material_by_sample(frames_train))
    return {
        key: matrix
        for key, matrix in pooled_confusions(groups_train).items()
        if len(groups_train[key]) == len(groups.get(key, []))
    }


def model_confusions(frames: dict[str, pd.DataFrame]) -> dict[str, NDArray[np.int64]]:
    """Return the confusion matrix per training base."""
    return {name: confusion_from_predictions(frame) for name, frame in frames.items()}


def train_generalization_gap_record(
    test_record: dict[str, Any],
    confusion_train: NDArray[np.int64] | None,
    indices: NDArray[np.intp] = CLASS_INDICES,
) -> dict[str, Any]:
    """Return ``train_`` metrics and the train minus test gap per metric.

    Without a train matrix all train values are NaN.
    """
    if confusion_train is None:
        train_record = dict.fromkeys(test_record, float("nan"))
    else:
        train_record = metrics_record(confusion_train, indices)
    record: dict[str, Any] = {f"train_{key}": value for key, value in train_record.items()}
    for metric in GENERALIZATION_GAP_METRICS:
        record[f"generalization_gap_{metric}"] = record[f"train_{metric}"] - test_record[metric]
    return record


def model_table(
    frames: dict[str, pd.DataFrame],
    confusions: dict[str, NDArray[np.int64]],
    frames_train: dict[str, pd.DataFrame],
    indices: NDArray[np.intp] = CLASS_INDICES,
) -> pd.DataFrame:
    """Build the per-model table of test, calibration, train and gap metrics.

    Raises
    ------
    ValueError
        If a train side has no test side or its row count differs from its matrix total.
    """
    orphans = sorted(set(frames_train) - set(frames))
    if orphans:
        raise ValueError(f"train sides without test side: {orphans}")
    records = []
    for name, frame in frames.items():
        base = parse_training_base_id(name)
        test_record = metrics_record(confusions[name], indices)
        frame_train = frames_train.get(name)
        if frame_train is None:
            n_train, confusion_train = float("nan"), None
        else:
            n_train, confusion_train = float(len(frame_train)), confusion_from_predictions(frame_train)
        record = {
            "training_base": name,
            "level": base.level,
            MATERIAL_GROUP_COL: base.material,
            "thickness_bin": base.thickness_bin,
            **test_record,
            **calibration_record(frame),
            "n_train": n_train,
            **train_generalization_gap_record(test_record, confusion_train, indices),
        }
        if frame_train is not None and record["n_train"] != record["train_n_test"]:
            raise ValueError(
                f"{name}: train file {record['n_train']:.0f} rows, "
                f"train matrix over the tree classes {record['train_n_test']:.0f}"
            )
        records.append(record)
    return pd.DataFrame(records)


def level_table(
    groups: dict[tuple[str, str], list[pd.DataFrame]],
    pooled: dict[tuple[str, str], NDArray[np.int64]],
    pooled_train: dict[tuple[str, str], NDArray[np.int64]],
    indices: NDArray[np.intp] = CLASS_INDICES,
) -> pd.DataFrame:
    """Build the pooled table per (level, material) group.

    Raises
    ------
    ValueError
        If a pooled train matrix has no level group.
    """
    orphans = sorted(set(pooled_train) - set(groups))
    if orphans:
        raise ValueError(f"pooled train matrices without level group: {orphans}")
    records = []
    for key, parts in groups.items():
        level, material = key
        matrix = pooled[key]
        test_record = metrics_record(matrix, indices)
        records.append(
            {
                "level": level,
                MATERIAL_GROUP_COL: material,
                "n_partitions": len(parts),
                **test_record,
                **calibration_record(pd.concat(parts, ignore_index=True)),
                **train_generalization_gap_record(test_record, pooled_train.get(key), indices),
            }
        )
    return pd.DataFrame(records)


def confusion_records(scope: str, keys: dict[str, Any], cm: ArrayLike) -> list[dict[str, Any]]:
    """Flatten a confusion matrix into one record per (true, predicted) cell."""
    matrix = np.asarray(cm)
    return [
        {
            "scope": scope,
            **keys,
            "true_class_index": int(true_index),
            "true_class": FOUR_CLASSES[true_index],
            "predicted_class_index": int(predicted_index),
            "predicted_class": FOUR_CLASSES[predicted_index],
            "count": int(matrix[true_index, predicted_index]),
        }
        for true_index in range(len(FOUR_CLASSES))
        for predicted_index in range(len(FOUR_CLASSES))
    ]


def confusion_table(
    confusions: dict[str, NDArray[np.int64]], pooled: dict[tuple[str, str], NDArray[np.int64]]
) -> pd.DataFrame:
    """Return the long confusion table of all models and pooled groups."""
    records: list[dict[str, Any]] = []
    for name, matrix in confusions.items():
        base = parse_training_base_id(name)
        keys = {"training_base": name, "level": base.level, MATERIAL_GROUP_COL: base.material}
        records.extend(confusion_records(MODEL_SCOPE, keys, matrix))
    for (level, material), matrix in pooled.items():
        keys = {"training_base": None, "level": level, MATERIAL_GROUP_COL: material}
        records.extend(confusion_records(LEVEL_SCOPE, keys, matrix))
    return pd.DataFrame(records)


def assert_matching_sample_ids(
    reference: set[Any], other: set[Any], n_reference: int, n_other: int, context: str
) -> None:
    """Raise ValueError if two test sides differ in sample ids or row count."""
    missing, extra = reference - other, other - reference
    if missing or extra or n_other != n_reference:
        raise ValueError(
            f"{context}: different test sets, {len(missing)} sample_ids missing on the second side, "
            f"{len(extra)} extra, {n_other} != {n_reference} rows"
        )


def paired_predictions(frames_by_level: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the level predictions on sample id into one paired table.

    Returns
    -------
    DataFrame
        Sample id, true label and one ``y_pred_<level>`` column per level, sorted by sample id.

    Raises
    ------
    ValueError
        If no level is present, the levels cover different test sets, or true labels differ.
    """
    levels = [level for level in LEVEL_ORDER if level in frames_by_level]
    if not levels:
        raise ValueError(f"no level of {list(LEVEL_ORDER)}: {sorted(frames_by_level)}")
    reference = set(frames_by_level[levels[0]][SAMPLE_ID_COLUMN])
    for level in levels:
        sample_ids = frames_by_level[level][SAMPLE_ID_COLUMN]
        context = f"{levels[0]} vs {level}"
        assert_matching_sample_ids(reference, set(sample_ids), len(reference), len(sample_ids), context)

    merged = frames_by_level[levels[0]][[SAMPLE_ID_COLUMN, TRUE_COLUMN]].copy()
    for level in levels:
        side = frames_by_level[level][[SAMPLE_ID_COLUMN, TRUE_COLUMN, PREDICTED_COLUMN]]
        merged = merged.merge(side, on=[SAMPLE_ID_COLUMN, TRUE_COLUMN], how="inner", validate="one_to_one")
        merged = merged.rename(columns={PREDICTED_COLUMN: f"{PREDICTED_COLUMN}_{level}"})
    if len(merged) != len(reference):
        raise ValueError(f"paired {len(merged)} of {len(reference)} test rows: true labels differ between levels")
    return merged.sort_values(SAMPLE_ID_COLUMN, ignore_index=True)


def comparison_table(paired: pd.DataFrame, inference: InferenceSettings = InferenceSettings()) -> pd.DataFrame:
    """Compare balanced accuracy between level pairs by paired bootstrap."""
    y_true = paired[TRUE_COLUMN].to_numpy()
    records = []
    for level_a, level_b in LEVEL_PAIRS:
        column_a, column_b = f"{PREDICTED_COLUMN}_{level_a}", f"{PREDICTED_COLUMN}_{level_b}"
        if column_a not in paired or column_b not in paired:
            continue
        records.append(
            {
                "level_a": level_a,
                "level_b": level_b,
                **paired_record(
                    y_true,
                    paired[column_a].to_numpy(),
                    paired[column_b].to_numpy(),
                    pooled_balanced_accuracy,
                    "balanced_accuracy",
                    inference,
                ),
            }
        )
    return pd.DataFrame(records)


PREDICTED_A = f"{PREDICTED_COLUMN}_a"
PREDICTED_B = f"{PREDICTED_COLUMN}_b"


def paired_runs(frame_a: pd.DataFrame, frame_b: pd.DataFrame, label: str) -> pd.DataFrame:
    """Join two runs' predictions of the same test set on sample id.

    Raises
    ------
    ValueError
        If the test sets or true labels differ.
    """
    ids_a, ids_b = set(frame_a[SAMPLE_ID_COLUMN]), set(frame_b[SAMPLE_ID_COLUMN])
    assert_matching_sample_ids(ids_a, ids_b, len(frame_a), len(frame_b), label)
    columns = [SAMPLE_ID_COLUMN, TRUE_COLUMN, PREDICTED_COLUMN]
    side_a = frame_a[columns].rename(columns={PREDICTED_COLUMN: PREDICTED_A})
    side_b = frame_b[columns].rename(columns={PREDICTED_COLUMN: PREDICTED_B})
    merged = side_a.merge(side_b, on=[SAMPLE_ID_COLUMN, TRUE_COLUMN], how="inner", validate="one_to_one")
    if len(merged) != len(ids_a):
        raise ValueError(f"{label}: paired {len(merged)} of {len(ids_a)} test rows: true labels differ between runs")
    return merged.sort_values(SAMPLE_ID_COLUMN, ignore_index=True)


def paired_runs_by_level(
    frames_a: dict[str, pd.DataFrame], frames_b: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Pair the level predictions of two runs for each level in both."""
    levels_a, levels_b = level_frames(frames_a), level_frames(frames_b)
    return {
        level: paired_runs(levels_a[level], levels_b[level], level)
        for level in LEVEL_ORDER
        if level in levels_a and level in levels_b
    }


def run_level_comparison_table(
    paired_by_level: dict[str, pd.DataFrame],
    run_a: str,
    run_b: str,
    inference: InferenceSettings = InferenceSettings(),
) -> pd.DataFrame:
    """Compare balanced accuracy per level of two runs by paired bootstrap."""
    records = []
    for level, paired in paired_by_level.items():
        records.append(
            {
                "level": level,
                "run_a": run_a,
                "run_b": run_b,
                **paired_record(
                    paired[TRUE_COLUMN].to_numpy(),
                    paired[PREDICTED_A].to_numpy(),
                    paired[PREDICTED_B].to_numpy(),
                    pooled_balanced_accuracy,
                    "balanced_accuracy",
                    inference,
                ),
            }
        )
    return pd.DataFrame(records)


def run_class_comparison_table(
    paired_by_level: dict[str, pd.DataFrame],
    run_a: str,
    run_b: str,
    inference: InferenceSettings = InferenceSettings(),
) -> pd.DataFrame:
    """Compare per-class recall per level of two runs by paired bootstrap."""
    records = []
    for level, paired in paired_by_level.items():
        y_true = paired[TRUE_COLUMN].to_numpy()
        y_pred_a, y_pred_b = paired[PREDICTED_A].to_numpy(), paired[PREDICTED_B].to_numpy()
        for class_index, class_name in enumerate(FOUR_CLASSES):
            # Bootstrap only the rows of this class, so resamples keep its support fixed.
            rows = y_true == class_index
            if not rows.any():
                logger.info("%s/%s: no test rows, skip", level, class_name)
                continue
            records.append(
                {
                    "level": level,
                    "class": class_name,
                    "class_index": class_index,
                    "run_a": run_a,
                    "run_b": run_b,
                    **paired_record(
                        y_true[rows],
                        y_pred_a[rows],
                        y_pred_b[rows],
                        partial(class_recall, class_index=class_index),
                        "recall",
                        inference,
                    ),
                }
            )
    return pd.DataFrame(records)


def run_model_delta_table(
    frames_a: dict[str, pd.DataFrame], frames_b: dict[str, pd.DataFrame], run_a: str, run_b: str
) -> pd.DataFrame:
    """Return the balanced accuracy delta per training base found in both runs."""
    records = []
    for name, frame_b in frames_b.items():
        if name not in frames_a:
            logger.info("%s: not in the reference run, skip", name)
            continue
        paired = paired_runs(frames_a[name], frame_b, name)
        y_true = paired[TRUE_COLUMN].to_numpy()
        base = parse_training_base_id(name)
        accuracy_a = pooled_balanced_accuracy(y_true, paired[PREDICTED_A].to_numpy())
        accuracy_b = pooled_balanced_accuracy(y_true, paired[PREDICTED_B].to_numpy())
        records.append(
            {
                "training_base": name,
                "level": base.level,
                MATERIAL_GROUP_COL: base.material,
                "thickness_bin": base.thickness_bin,
                "run_a": run_a,
                "run_b": run_b,
                "n_paired": len(paired),
                "balanced_accuracy_a": accuracy_a,
                "balanced_accuracy_b": accuracy_b,
                "delta_balanced_accuracy": accuracy_a - accuracy_b,
            }
        )
    return pd.DataFrame(records)


def write_table(frame: pd.DataFrame, out_dir: Path, name: str) -> None:
    """Write a table as parquet and CSV."""
    frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    frame.to_csv(out_dir / f"{name}.csv", index=False)


def summary_head(inference: InferenceSettings) -> dict[str, Any]:
    """Return class order and inference settings for a summary file."""
    return {
        "class_order": list(FOUR_CLASSES),
        "alpha": inference.alpha,
        "bootstrap_resamples": inference.n_resamples,
        "seed": inference.seed,
    }


def build_summary(
    tables: dict[str, pd.DataFrame],
    confusions: dict[str, NDArray[np.int64]],
    pooled: dict[tuple[str, str], NDArray[np.int64]],
    paired: pd.DataFrame,
    inference: InferenceSettings,
) -> dict[str, Any]:
    """Collect tables, confusion matrices and settings into one summary."""
    return {
        **summary_head(inference),
        "training_bases": list(confusions),
        "n_paired": len(paired),
        "model_confusion_matrices": {name: matrix.tolist() for name, matrix in confusions.items()},
        "pooled_confusion_matrices": {
            f"{level}|{material}": matrix.tolist() for (level, material), matrix in pooled.items()
        },
        **{name: tables[name].to_dict("records") for name in TABLE_NAMES if name != CONFUSION_TABLE},
        **git_revision(),
    }


def run_comparison(
    run_dir: str | Path,
    reference_dir: str | Path,
    out_dir: str | Path | None = None,
    inference: InferenceSettings = InferenceSettings(),
) -> dict[str, Any]:
    """Compare a run with a reference run on the same test set.

    Parameters
    ----------
    run_dir : str or Path
        Run folder, side b.
    reference_dir : str or Path
        Reference run folder, side a. Read only.
    out_dir : str or Path, default=None
        Pooled output folder. None uses the pooled subfolder of ``run_dir``.
    inference : InferenceSettings, default=InferenceSettings()
        Alpha, bootstrap resamples and seed.

    Returns
    -------
    dict
        Summary written to the run comparison JSON file.
    """
    run_dir, reference_dir = Path(run_dir), Path(reference_dir)
    pooled_dir = resolve_pooled_dir(run_dir, out_dir)
    target = pooled_dir / RUN_COMPARISON_SUBDIR
    run_a, run_b = reference_dir.name, run_dir.name
    logger.info("run comparison: %s (reference) vs %s", run_a, run_b)

    frames_a, frames_b = load_predictions(reference_dir), load_predictions(run_dir)
    paired_by_level = paired_runs_by_level(frames_a, frames_b)

    tables = {
        RUN_LEVEL_COMPARISON_TABLE: run_level_comparison_table(paired_by_level, run_a, run_b, inference),
        RUN_CLASS_COMPARISON_TABLE: run_class_comparison_table(paired_by_level, run_a, run_b, inference),
        RUN_MODEL_DELTA_TABLE: run_model_delta_table(frames_a, frames_b, run_a, run_b),
    }
    target.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        write_table(table, target, name)

    summary = {
        "run_a": run_a,
        "run_b": run_b,
        **summary_head(inference),
        **{name: table.to_dict("records") for name, table in tables.items()},
        **git_revision(),
    }
    write_text_atomic(target / RUN_COMPARISON_SUMMARY_FILE, json.dumps(serialize(summary), indent=2))
    logger.info("run comparison written: %s", target)
    return summary


def run_evaluation(
    run_dir: str | Path,
    out_dir: str | Path | None = None,
    inference: InferenceSettings = InferenceSettings(),
    reference_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Pool the predictions of a run, write the evaluation tables and the summary.

    Parameters
    ----------
    run_dir : str or Path
        Run folder with one subfolder per training base.
    out_dir : str or Path, default=None
        Output folder. None uses the pooled subfolder of ``run_dir``.
    inference : InferenceSettings, default=InferenceSettings()
        Alpha, bootstrap resamples and seed.
    reference_dir : str or Path, default=None
        Reference run for a paired run comparison. None skips it.

    Returns
    -------
    dict
        Summary written to the summary JSON file.

    Notes
    -----
    Runs after ``run_base`` has written the outputs of every training base in ``run_dir``.
    """
    run_dir = Path(run_dir)
    target = resolve_pooled_dir(run_dir, out_dir)
    target.mkdir(parents=True, exist_ok=True)

    frames = load_predictions(run_dir)
    classes = tree_classes(run_dir, list(frames))
    indices = class_indices(classes)
    if len(classes) != len(FOUR_CLASSES):
        logger.info("tree classes: %s", ", ".join(classes))
    # Pool confusion matrices per level and material group
    materials = material_by_sample(frames)
    groups = partition_frames(frames, materials)
    pooled = pooled_confusions(groups)
    # Pair test predictions of the same samples across levels
    frames_by_level = level_frames(frames)
    paired = paired_predictions(frames_by_level)
    logger.info("paired test rows over %d levels: %d", len(frames_by_level), len(paired))

    # Train predictions feed only the generalization gap columns.
    frames_train = load_predictions_train(run_dir, frames)
    assert_bottom_up_train_ids(frames_train)
    pooled_train = complete_pooled_train(frames_train, groups)

    # Build and write the evaluation tables
    confusions = model_confusions(frames)
    tables = {
        MODEL_TABLE: model_table(frames, confusions, frames_train, indices),
        LEVEL_TABLE: level_table(groups, pooled, pooled_train, indices),
        CONFUSION_TABLE: confusion_table(confusions, pooled),
        COMPARISON_TABLE: comparison_table(paired, inference),
        DLO_CRITICAL_ERROR_TABLE: dlo_critical_error_table(confusions, indices),
    }
    for name in TABLE_NAMES:
        write_table(tables[name], target, name)

    summary = build_summary(tables, confusions, pooled, paired, inference)
    write_text_atomic(target / SUMMARY_FILE, json.dumps(serialize(summary), indent=2))
    logger.info("pooled evaluation written: %s", target)

    if reference_dir is not None:
        run_comparison(run_dir, reference_dir, target, inference)
    return summary
