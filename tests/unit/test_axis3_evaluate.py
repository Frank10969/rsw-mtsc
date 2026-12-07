from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes.axis3_heterogeneity.core import evaluate as ev
from axes.axis3_heterogeneity.core.artifact_layout import (
    POOLED_SUBDIR,
)
from lib.constants import SAMPLE_ID_COLUMN
from lib.evaluation.metrics import aggregate_metrics_from_confusion_matrix
from lib.evaluation.stats import InferenceSettings
from lib.splits.axis3 import (
    CRITICAL_ERROR_LABEL,
    FOUR_CLASSES,
    LEVEL_DLO,
    MATERIAL_GROUPS,
    THICKNESS_LABELS,
)
from tests.unit.axis3_fakes import write_training_base_tree

N_CLASSES = len(FOUR_CLASSES)
PARTITION_ROWS = 12
TEST_RESAMPLES = 50
TEST_INFERENCE = InferenceSettings(n_resamples=TEST_RESAMPLES)
CONFIDENT_PROBA = 0.7

TRAIN_ID_OFFSET = 100_000
TRAIN_PARTITION_ROWS = (40, 44, 48, 52, 56, 60)


def safe_class_name(name: str) -> str:
    return name.replace(" ", "_")


def prediction_frame(sample_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    rest = (1.0 - CONFIDENT_PROBA) / (N_CLASSES - 1)
    proba = np.full((len(sample_ids), N_CLASSES), rest)
    proba[np.arange(len(sample_ids)), y_pred] = CONFIDENT_PROBA
    columns = {f"proba_{safe_class_name(name)}": proba[:, index] for index, name in enumerate(FOUR_CLASSES)}
    return pd.DataFrame({SAMPLE_ID_COLUMN: sample_ids, "y_true": y_true, "y_pred": y_pred, **columns})


def noisy_predictions(y_true: np.ndarray, generator: np.random.Generator, error_rate: float) -> np.ndarray:
    y_pred = y_true.copy()
    wrong = generator.random(len(y_true)) < error_rate
    y_pred[wrong] = (y_true[wrong] + 1) % N_CLASSES
    return y_pred


def side_frames(
    partitions: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    generator: np.random.Generator,
    error_rates: tuple[float, float, float],
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for (material, thickness_bin), (ids, y_true) in partitions.items():
        frames[f"dlo_{material}_{thickness_bin}"] = prediction_frame(
            ids, y_true, noisy_predictions(y_true, generator, error_rates[2])
        )

    for material in MATERIAL_GROUPS:
        ids = np.concatenate([partitions[(material, thickness_bin)][0] for thickness_bin in THICKNESS_LABELS])
        y_true = np.concatenate([partitions[(material, thickness_bin)][1] for thickness_bin in THICKNESS_LABELS])
        frames[f"dm_{material}"] = prediction_frame(ids, y_true, noisy_predictions(y_true, generator, error_rates[1]))

    ids = np.concatenate([value[0] for value in partitions.values()])
    y_true = np.concatenate([value[1] for value in partitions.values()])
    frames["dhi"] = prediction_frame(ids, y_true, noisy_predictions(y_true, generator, error_rates[0]))
    return frames


def build_run_tree(
    root: Path,
    seed: int,
    error_rates: tuple[float, float, float],
    train_error_rates: tuple[float, float, float] | None = None,
) -> Path:
    generator = np.random.default_rng(seed)
    partitions: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    next_id = 0
    for material in MATERIAL_GROUPS:
        for thickness_bin in THICKNESS_LABELS:
            ids = np.arange(next_id, next_id + PARTITION_ROWS)
            next_id += PARTITION_ROWS
            y_true = np.tile(np.arange(N_CLASSES), PARTITION_ROWS // N_CLASSES)
            if (material, thickness_bin) == (MATERIAL_GROUPS[0], THICKNESS_LABELS[0]):
                y_true = np.where(y_true == N_CLASSES - 1, 0, y_true)
            partitions[(material, thickness_bin)] = (ids, y_true)

    test_frames = side_frames(partitions, generator, error_rates)

    train_frames: dict[str, pd.DataFrame] = {}
    if train_error_rates is not None:
        train_partitions: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        next_train_id = TRAIN_ID_OFFSET
        for (material, thickness_bin), n_rows in zip(partitions, TRAIN_PARTITION_ROWS):
            ids = np.arange(next_train_id, next_train_id + n_rows)
            next_train_id += n_rows
            y_true = np.tile(np.arange(N_CLASSES), n_rows // N_CLASSES)
            train_partitions[(material, thickness_bin)] = (ids, y_true)

        train_frames = side_frames(train_partitions, generator, train_error_rates)

    for name, frame in test_frames.items():
        write_training_base_tree(root / name, frame, predictions_train=train_frames.get(name))
    return root


@pytest.fixture
def artifact_root(tmp_path: Path) -> Path:
    return build_run_tree(tmp_path / "main", seed=3, error_rates=(0.3, 0.2, 0.1), train_error_rates=(0.1, 0.05, 0.02))


def test_level_metrics_come_from_the_pooled_matrix_not_from_averaged_partitions(artifact_root: Path) -> None:
    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)
    table = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.LEVEL_TABLE}.parquet")
    models = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.MODEL_TABLE}.parquet")

    level_rows = table[table["material_group"] == ev.ALL_MATERIALS]
    dlo = level_rows[level_rows["level"] == LEVEL_DLO].iloc[0]
    confusions = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.CONFUSION_TABLE}.parquet")
    pooled = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    dlo_cells = confusions[
        (confusions["scope"] == ev.LEVEL_SCOPE)
        & (confusions["level"] == LEVEL_DLO)
        & (confusions["material_group"] == ev.ALL_MATERIALS)
    ]
    for _index, cell_row in dlo_cells.iterrows():
        pooled[int(cell_row["true_class_index"]), int(cell_row["predicted_class_index"])] = int(cell_row["count"])

    assert len(level_rows) == 3
    assert dlo["n_partitions"] == len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)
    assert dlo["balanced_accuracy"] == pytest.approx(
        aggregate_metrics_from_confusion_matrix(pooled)["balanced_accuracy"]
    )
    unweighted = models[models["level"] == LEVEL_DLO]["balanced_accuracy"].mean()
    assert dlo["balanced_accuracy"] != pytest.approx(unweighted)


THREE_CLASSES = tuple(name for name in FOUR_CLASSES if name != CRITICAL_ERROR_LABEL)
EMPTY_CRITICAL_ERROR_MATRIX = np.array([[8, 2, 0, 0], [1, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 4]])


def test_class_restriction_averages_f1_macro_over_the_three_present_classes() -> None:
    three = ev.metrics_record(EMPTY_CRITICAL_ERROR_MATRIX, ev.class_indices(THREE_CLASSES))
    four = ev.metrics_record(EMPTY_CRITICAL_ERROR_MATRIX)

    per_class = [three[f"f1_{safe_class_name(name)}"] for name in THREE_CLASSES]
    assert three["f1_macro"] == pytest.approx(float(np.mean(per_class)))
    assert four["f1_macro"] == pytest.approx(three["f1_macro"] * len(THREE_CLASSES) / len(FOUR_CLASSES))
