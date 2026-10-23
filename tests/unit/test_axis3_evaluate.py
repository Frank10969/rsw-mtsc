from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("resource")

from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE
from axes.axis3_heterogeneity.core import evaluate as ev
from axes.axis3_heterogeneity.core.artifact_layout import (
    LEVEL_ORDER,
    POOLED_SUBDIR,
    PREDICTIONS_FILE,
    PREDICTIONS_TRAIN_FILE,
    RUN_CLASS_COMPARISON_TABLE,
    RUN_COMPARISON_SUBDIR,
    RUN_LEVEL_COMPARISON_TABLE,
    RUN_MODEL_DELTA_TABLE,
)
from lib.constants import SAMPLE_ID_COLUMN
from lib.evaluation.metrics import aggregate_metrics_from_confusion_matrix
from lib.evaluation.stats import InferenceSettings
from lib.splits.axis3 import (
    CRITICAL_ERROR_LABEL,
    FOUR_CLASSES,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    MATERIAL_GROUP_COL,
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

VERDICT_MARKERS = (
    "significant",
    "verdict",
    "viab",
    "success",
    "failure",
    "criterion",
    "reject",
    "threshold",
    "passed",
    "failed",
)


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


@pytest.fixture
def artifact_root_no_train(tmp_path: Path) -> Path:
    return build_run_tree(tmp_path / "main_no_train", seed=3, error_rates=(0.3, 0.2, 0.1))


@pytest.fixture
def reference_artifact_root(tmp_path: Path) -> Path:
    return build_run_tree(tmp_path / "reference", seed=11, error_rates=(0.15, 0.1, 0.05))


def contains_verdict_marker(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in VERDICT_MARKERS)


def test_confusion_keeps_the_global_class_order_when_a_class_is_absent() -> None:
    frame = prediction_frame(np.arange(3), np.array([0, 1, 1]), np.array([0, 1, 3]))

    matrix = ev.confusion_from_predictions(frame)

    assert matrix.shape == (N_CLASSES, N_CLASSES)
    assert matrix[N_CLASSES - 1].sum() == 0
    assert matrix[:, N_CLASSES - 1].sum() == 1


def test_pooling_sums_the_count_matrices_and_leaves_an_absent_class_at_zero() -> None:
    with_class = prediction_frame(np.arange(2), np.array([3, 3]), np.array([3, 0]))
    without_class = prediction_frame(np.arange(2, 4), np.array([0, 0]), np.array([0, 0]))

    pooled = ev.pool_confusions([ev.confusion_from_predictions(f) for f in (with_class, without_class)])

    assert pooled[3, 3] == 1
    assert pooled[3].sum() == 2
    assert pooled[0].sum() == 2
    assert pooled.sum() == 4


def test_pooled_recall_is_the_case_weighted_mean_of_the_partition_recalls() -> None:
    large = prediction_frame(np.arange(10), np.full(10, 1), np.array([1] * 9 + [0]))
    small = prediction_frame(np.arange(10, 12), np.full(2, 1), np.array([0, 0]))
    matrices = [ev.confusion_from_predictions(frame) for frame in (large, small)]

    pooled = ev.pool_confusions(matrices)
    pooled_recall = pooled[1, 1] / pooled[1].sum()
    partition_recalls = np.array([matrix[1, 1] / matrix[1].sum() for matrix in matrices])
    supports = np.array([matrix[1].sum() for matrix in matrices])

    assert pooled_recall == pytest.approx((supports * partition_recalls).sum() / supports.sum())
    assert pooled_recall == pytest.approx(0.75)
    assert partition_recalls.mean() == pytest.approx(0.45)


def test_pooled_confusion_equals_the_confusion_over_the_concatenated_predictions() -> None:
    frames = [
        prediction_frame(np.arange(4), np.array([0, 1, 2, 3]), np.array([0, 1, 1, 3])),
        prediction_frame(np.arange(4, 8), np.array([0, 0, 2, 2]), np.array([1, 0, 2, 0])),
    ]

    pooled = ev.pool_confusions([ev.confusion_from_predictions(frame) for frame in frames])
    direct = ev.confusion_from_predictions(pd.concat(frames, ignore_index=True))

    np.testing.assert_array_equal(pooled, direct)
    ev.assert_pooled_equals_concatenated(frames, pooled, "test_case")


def test_selfcheck_rejects_a_pooled_matrix_that_lost_a_count() -> None:
    frames = [prediction_frame(np.arange(4), np.array([0, 1, 2, 3]), np.array([0, 1, 1, 3]))]
    tampered = ev.pool_confusions([ev.confusion_from_predictions(frames[0])])
    tampered[0, 0] += 1

    with pytest.raises(ValueError, match="test_case"):
        ev.assert_pooled_equals_concatenated(frames, tampered, "test_case")


def test_metrics_record_carries_support_and_per_class_figures() -> None:
    matrix = np.array([[8, 2, 0, 0], [1, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 4]])

    record = ev.metrics_record(matrix)

    assert record["n_test"] == 18
    assert record[f"support_{safe_class_name(FOUR_CLASSES[0])}"] == 10
    assert record[f"support_{safe_class_name(FOUR_CLASSES[2])}"] == 0
    assert record[f"recall_{safe_class_name(FOUR_CLASSES[0])}"] == pytest.approx(0.8)
    expected = aggregate_metrics_from_confusion_matrix(matrix)
    assert record["balanced_accuracy"] == pytest.approx(expected["balanced_accuracy"])


def test_dlo_critical_error_table_reports_n_hits_and_recall() -> None:
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    matrix[2, 2] = 6
    matrix[2, 0] = 2
    confusions = {"dlo_ahss_t1": matrix, "dhi": np.eye(N_CLASSES, dtype=np.int64)}

    table = ev.dlo_critical_error_table(confusions)

    assert len(table) == 1
    row = table.iloc[0]
    assert row["training_base"] == "dlo_ahss_t1"
    assert row[MATERIAL_GROUP_COL] == "ahss"
    assert row["thickness_bin"] == "t1"
    assert row["true_class"] == FOUR_CLASSES[2]
    assert row["n_test"] == 8
    assert row["hits"] == 6
    assert row["recall"] == pytest.approx(0.75)


def test_dlo_critical_error_table_keeps_a_zero_case_partition_without_division_by_zero() -> None:
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    matrix[0, 0] = 5
    confusions = {"dlo_conv_steel_t2": matrix}

    table = ev.dlo_critical_error_table(confusions)

    assert len(table) == 1
    row = table.iloc[0]
    assert row["n_test"] == 0
    assert row["hits"] == 0
    assert pd.isna(row["recall"])


def test_dlo_critical_error_table_keeps_only_dlo_sorted_by_material_and_thickness() -> None:
    matrix = np.eye(N_CLASSES, dtype=np.int64)
    confusions = {"dlo_phs_t2": matrix, "dlo_ahss_t1": matrix, "dhi": matrix, "dm_ahss": matrix, "dlo_ahss_t2": matrix}

    table = ev.dlo_critical_error_table(confusions)

    assert list(table["training_base"]) == ["dlo_ahss_t1", "dlo_ahss_t2", "dlo_phs_t2"]


def paired_frame_with_known_discordance() -> pd.DataFrame:
    pattern = [(True, True)] * 10 + [(True, False)] * 1 + [(False, True)] * 8 + [(False, False)] * 5
    y_true = np.array([index % 2 for index in range(len(pattern))])
    predictions = {
        LEVEL_DHI: np.array([t if a else (t + 1) % N_CLASSES for t, (a, _b) in zip(y_true, pattern)]),
        LEVEL_DM: np.array([t if b else (t + 1) % N_CLASSES for t, (_a, b) in zip(y_true, pattern)]),
        LEVEL_DLO: np.array([t if index % 3 else (t + 2) % N_CLASSES for index, t in enumerate(y_true)]),
    }
    return pd.DataFrame(
        {
            SAMPLE_ID_COLUMN: np.arange(len(pattern)),
            "y_true": y_true,
            **{f"y_pred_{level}": values for level, values in predictions.items()},
        }
    )


def test_paired_predictions_rejects_divergent_sample_id_sets() -> None:
    y_true = np.array([0, 1, 2, 3])
    complete = prediction_frame(np.arange(4), y_true, y_true)
    shifted = prediction_frame(np.arange(1, 5), y_true, y_true)

    with pytest.raises(ValueError, match=LEVEL_DM):
        ev.paired_predictions({LEVEL_DHI: complete, LEVEL_DM: shifted})


def test_paired_predictions_names_an_empty_level_inventory() -> None:
    with pytest.raises(ValueError, match="no level"):
        ev.paired_predictions({})


def test_paired_predictions_rejects_diverging_true_labels() -> None:
    y_true = np.array([0, 1, 2, 3])
    complete = prediction_frame(np.arange(4), y_true, y_true)
    relabelled = prediction_frame(np.arange(4), np.array([0, 1, 2, 0]), y_true)

    with pytest.raises(ValueError, match="true labels differ"):
        ev.paired_predictions({LEVEL_DHI: complete, LEVEL_DM: relabelled})


def test_comparison_table_reports_the_bootstrap_interval_around_the_observed_delta() -> None:
    paired = paired_frame_with_known_discordance()

    table = ev.comparison_table(paired, inference=TEST_INFERENCE)
    row = table[(table["level_a"] == LEVEL_DHI) & (table["level_b"] == LEVEL_DM)].iloc[0]
    y_true = paired["y_true"].to_numpy()
    observed = ev.pooled_balanced_accuracy(
        y_true, paired[f"y_pred_{LEVEL_DHI}"].to_numpy()
    ) - ev.pooled_balanced_accuracy(y_true, paired[f"y_pred_{LEVEL_DM}"].to_numpy())

    assert row["delta_balanced_accuracy"] == pytest.approx(observed)
    assert row["delta_ci_low"] <= row["delta_balanced_accuracy"] <= row["delta_ci_high"]
    assert row["n_paired"] == len(paired)


def test_comparison_table_has_no_verdict_columns() -> None:
    table = ev.comparison_table(paired_frame_with_known_discordance(), inference=TEST_INFERENCE)

    assert not [column for column in table.columns if contains_verdict_marker(column)]


def test_run_evaluation_writes_the_pooled_tables(artifact_root: Path) -> None:
    out_dir = artifact_root / POOLED_SUBDIR

    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    for name in ev.TABLE_NAMES:
        assert (out_dir / f"{name}.parquet").exists()
        assert (out_dir / f"{name}.csv").exists()
    assert (out_dir / ev.SUMMARY_FILE).exists()


def test_per_model_table_holds_all_ten_models_with_calibration(artifact_root: Path) -> None:
    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    table = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.MODEL_TABLE}.parquet")

    assert len(table) == 10
    assert set(table["level"]) == {LEVEL_DHI, LEVEL_DM, LEVEL_DLO}
    assert table["classwise_ece"].notna().all()
    assert table["class_averaged_brier"].notna().all()
    assert table[f"support_{safe_class_name(FOUR_CLASSES[0])}"].gt(0).all()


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


def test_material_diagnostics_split_every_level_including_dhi(artifact_root: Path) -> None:
    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    table = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.LEVEL_TABLE}.parquet")
    material_rows = table[table["material_group"] != ev.ALL_MATERIALS]
    dhi_materials = material_rows[material_rows["level"] == LEVEL_DHI]
    dhi_level = table[(table["level"] == LEVEL_DHI) & (table["material_group"] == ev.ALL_MATERIALS)].iloc[0]

    assert set(dhi_materials["material_group"]) == set(MATERIAL_GROUPS)
    assert dhi_materials["n_test"].sum() == dhi_level["n_test"]


def test_run_evaluation_writes_the_dlo_critical_error_table(artifact_root: Path) -> None:
    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    table = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.DLO_CRITICAL_ERROR_TABLE}.parquet")

    assert len(table) == len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)
    assert set(table["training_base"]) == {
        f"dlo_{material}_{thickness_bin}" for material in MATERIAL_GROUPS for thickness_bin in THICKNESS_LABELS
    }
    assert table["true_class"].eq(FOUR_CLASSES[2]).all()
    assert (table["n_test"] == PARTITION_ROWS // N_CLASSES).all()


def test_summary_json_is_neutral(artifact_root: Path) -> None:
    summary = ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)
    text = (artifact_root / POOLED_SUBDIR / ev.SUMMARY_FILE).read_text(encoding="utf-8")

    assert summary["class_order"] == list(FOUR_CLASSES)
    assert not contains_verdict_marker(text)


def test_summary_carries_every_confusion_matrix(artifact_root: Path) -> None:
    summary = ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    assert set(summary["model_confusion_matrices"]) == set(summary["training_bases"])
    assert f"{LEVEL_DHI}|{ev.ALL_MATERIALS}" in summary["pooled_confusion_matrices"]
    assert np.asarray(summary["pooled_confusion_matrices"][f"{LEVEL_DLO}|{ev.ALL_MATERIALS}"]).shape == (
        N_CLASSES,
        N_CLASSES,
    )


def test_run_evaluation_is_deterministic(artifact_root: Path) -> None:
    out_dir = artifact_root / POOLED_SUBDIR

    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)
    first = {name: (out_dir / f"{name}.csv").read_text(encoding="utf-8") for name in ev.TABLE_NAMES}
    first_summary = (out_dir / ev.SUMMARY_FILE).read_text(encoding="utf-8")

    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)
    second = {name: (out_dir / f"{name}.csv").read_text(encoding="utf-8") for name in ev.TABLE_NAMES}

    assert first == second
    assert first_summary == (out_dir / ev.SUMMARY_FILE).read_text(encoding="utf-8")


def test_incomplete_training_bases_are_skipped(artifact_root: Path) -> None:
    (artifact_root / "dhi" / METRICS_FILE).unlink()

    frames = ev.load_predictions(artifact_root)

    assert "dhi" not in frames
    assert len(frames) == 9


RUN_A = "full"
RUN_B = "ablation"


def run_pair_with_known_discordance() -> tuple[pd.DataFrame, pd.DataFrame]:
    correct_a = [True] * 10 + [True] * 1 + [False] * 8 + [False] * 5
    correct_b = [True] * 10 + [False] * 1 + [True] * 8 + [False] * 5
    y_true = np.tile(np.arange(N_CLASSES), len(correct_a) // N_CLASSES)
    sample_ids = np.arange(len(y_true))
    wrong = (y_true + 1) % N_CLASSES
    y_pred_a = np.where(correct_a, y_true, wrong)
    y_pred_b = np.where(correct_b, y_true, wrong)
    return (
        prediction_frame(sample_ids, y_true, y_pred_a),
        prediction_frame(sample_ids, y_true, y_pred_b),
    )


def test_paired_runs_rejects_divergent_sample_id_sets() -> None:
    y_true = np.array([0, 1, 2, 3])
    complete = prediction_frame(np.arange(4), y_true, y_true)
    shifted = prediction_frame(np.arange(1, 5), y_true, y_true)

    with pytest.raises(ValueError, match=LEVEL_DHI):
        ev.paired_runs(complete, shifted, LEVEL_DHI)


def test_paired_runs_rejects_diverging_true_labels() -> None:
    y_true = np.array([0, 1, 2, 3])
    complete = prediction_frame(np.arange(4), y_true, y_true)
    relabelled = prediction_frame(np.arange(4), np.array([0, 1, 2, 0]), y_true)

    with pytest.raises(ValueError, match="true labels differ"):
        ev.paired_runs(complete, relabelled, LEVEL_DHI)


def test_run_level_comparison_reports_the_balanced_accuracy_delta() -> None:
    frame_a, frame_b = run_pair_with_known_discordance()
    paired = {LEVEL_DHI: ev.paired_runs(frame_a, frame_b, LEVEL_DHI)}
    table = ev.run_level_comparison_table(paired, RUN_A, RUN_B, inference=TEST_INFERENCE)
    row = table.iloc[0]

    assert row["level"] == LEVEL_DHI
    assert row["run_a"] == RUN_A and row["run_b"] == RUN_B
    assert row["delta_balanced_accuracy"] == pytest.approx(
        ev.pooled_balanced_accuracy(frame_a["y_true"], frame_a["y_pred"])
        - ev.pooled_balanced_accuracy(frame_b["y_true"], frame_b["y_pred"])
    )


def test_run_class_comparison_uses_only_the_rows_of_the_true_class() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    sample_ids = np.arange(len(y_true))
    frame_a = prediction_frame(sample_ids, y_true, np.array([0, 0, 0, 1, 1, 1, 0, 0]))
    frame_b = prediction_frame(sample_ids, y_true, np.array([0, 1, 1, 1, 1, 1, 1, 1]))

    paired = {LEVEL_DHI: ev.paired_runs(frame_a, frame_b, LEVEL_DHI)}
    table = ev.run_class_comparison_table(paired, RUN_A, RUN_B, inference=TEST_INFERENCE)
    by_class = table.set_index("class")

    assert set(by_class.index) == {FOUR_CLASSES[0], FOUR_CLASSES[1]}
    assert by_class.loc[FOUR_CLASSES[0], "n_paired"] == 4
    assert by_class.loc[FOUR_CLASSES[0], "recall_a"] == pytest.approx(0.75)
    assert by_class.loc[FOUR_CLASSES[0], "recall_b"] == pytest.approx(0.25)
    assert by_class.loc[FOUR_CLASSES[0], "delta_recall"] == pytest.approx(0.5)
    assert by_class.loc[FOUR_CLASSES[1], "recall_a"] == pytest.approx(0.5)
    assert by_class.loc[FOUR_CLASSES[1], "recall_b"] == pytest.approx(1.0)


def test_run_comparison_writes_its_tables_beside_the_pooled_ones(
    artifact_root: Path, reference_artifact_root: Path, tmp_path: Path
) -> None:
    target = tmp_path / "pooled"
    summary = ev.run_comparison(artifact_root, reference_artifact_root, target, inference=TEST_INFERENCE)
    comparison_dir = target / RUN_COMPARISON_SUBDIR

    for name in (RUN_LEVEL_COMPARISON_TABLE, RUN_CLASS_COMPARISON_TABLE, RUN_MODEL_DELTA_TABLE):
        assert (comparison_dir / f"{name}.parquet").exists()
        assert (comparison_dir / f"{name}.csv").exists()
    assert summary["run_a"] == reference_artifact_root.name
    assert summary["run_b"] == artifact_root.name
    assert len(summary[RUN_LEVEL_COMPARISON_TABLE]) == len(LEVEL_ORDER)


def test_both_summaries_open_with_the_same_inference_head(
    artifact_root: Path, reference_artifact_root: Path, tmp_path: Path
) -> None:
    inference = InferenceSettings(alpha=0.1, n_resamples=TEST_RESAMPLES, seed=7)
    target = tmp_path / "pooled"
    pooled_summary = ev.run_evaluation(
        artifact_root, target, inference=inference, reference_dir=reference_artifact_root
    )
    comparison_summary = json.loads(
        (target / RUN_COMPARISON_SUBDIR / ev.RUN_COMPARISON_SUMMARY_FILE).read_text(encoding="utf-8")
    )

    head = {
        "class_order": list(FOUR_CLASSES),
        "alpha": inference.alpha,
        "bootstrap_resamples": inference.n_resamples,
        "seed": inference.seed,
    }
    for summary in (pooled_summary, comparison_summary):
        assert {key: summary[key] for key in head} == head
        assert "git_commit" in summary and "git_clean" in summary


def test_run_comparison_model_deltas_carry_no_test_statistics(
    artifact_root: Path, reference_artifact_root: Path
) -> None:
    frames_b = ev.load_predictions(artifact_root)
    frames_a = ev.load_predictions(reference_artifact_root)

    table = ev.run_model_delta_table(frames_a, frames_b, RUN_A, RUN_B)

    assert len(table) == len(frames_b)
    assert not [column for column in table.columns if "pvalue" in column or column.startswith("delta_ci")]
    assert "delta_balanced_accuracy" in table.columns


def test_run_evaluation_without_a_reference_dir_writes_no_comparison(artifact_root: Path) -> None:
    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    assert not (artifact_root / "pooled" / RUN_COMPARISON_SUBDIR).exists()


TRAIN_COLUMNS = [f"train_{key}" for key in ev.metrics_record(np.eye(N_CLASSES, dtype=np.int64))]


def test_train_and_generalization_gap_columns_are_present_and_filled_for_all_and_material_rows(
    artifact_root: Path,
) -> None:
    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    level = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.LEVEL_TABLE}.parquet")
    model = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.MODEL_TABLE}.parquet")

    for column in (
        *TRAIN_COLUMNS,
        "generalization_gap_balanced_accuracy",
        "generalization_gap_f1_macro",
        "generalization_gap_mcc",
    ):
        assert column in level.columns
        assert level[column].notna().all()
    assert level[level[MATERIAL_GROUP_COL] != ev.ALL_MATERIALS]["train_balanced_accuracy"].notna().all()

    assert "n_train" in model.columns
    assert model["n_train"].notna().all()
    for column in (
        *TRAIN_COLUMNS,
        "generalization_gap_balanced_accuracy",
        "generalization_gap_f1_macro",
        "generalization_gap_mcc",
    ):
        assert column in model.columns
        assert model[column].notna().all()


def test_generalization_gap_equals_train_minus_test_for_the_same_row(artifact_root: Path) -> None:
    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    level = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.LEVEL_TABLE}.parquet")
    model = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.MODEL_TABLE}.parquet")

    for metric in ev.GENERALIZATION_GAP_METRICS:
        np.testing.assert_allclose(
            level[f"generalization_gap_{metric}"].to_numpy(dtype=float),
            (level[f"train_{metric}"] - level[metric]).to_numpy(dtype=float),
        )
        np.testing.assert_allclose(
            model[f"generalization_gap_{metric}"].to_numpy(dtype=float),
            (model[f"train_{metric}"] - model[metric]).to_numpy(dtype=float),
        )


def test_level_train_metrics_come_from_the_pooled_matrix_not_from_averaged_partitions(artifact_root: Path) -> None:
    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)
    level = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.LEVEL_TABLE}.parquet")
    model = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.MODEL_TABLE}.parquet")

    dlo_level = level[(level["level"] == LEVEL_DLO) & (level[MATERIAL_GROUP_COL] == ev.ALL_MATERIALS)].iloc[0]
    dlo_models = model[model["level"] == LEVEL_DLO]

    pooled = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for name in dlo_models["training_base"]:
        frame = pd.read_parquet(artifact_root / name / PREDICTIONS_TRAIN_FILE)
        pooled += ev.confusion_from_predictions(frame)
    expected = aggregate_metrics_from_confusion_matrix(pooled)["balanced_accuracy"]

    assert dlo_level["train_balanced_accuracy"] == pytest.approx(expected)
    unweighted = dlo_models["train_balanced_accuracy"].mean()
    assert dlo_level["train_balanced_accuracy"] != pytest.approx(unweighted)


def test_bottom_up_violation_aborts_the_evaluation(tmp_path: Path) -> None:
    root = build_run_tree(
        tmp_path / "broken", seed=5, error_rates=(0.3, 0.2, 0.1), train_error_rates=(0.1, 0.05, 0.02)
    )
    dhi_train = pd.read_parquet(root / "dhi" / PREDICTIONS_TRAIN_FILE)
    tampered = dhi_train.copy()
    tampered.loc[0, SAMPLE_ID_COLUMN] = int(tampered[SAMPLE_ID_COLUMN].max()) + 1
    tampered.to_parquet(root / "dhi" / PREDICTIONS_TRAIN_FILE, index=False)

    with pytest.raises(ValueError, match="D-HI"):
        ev.run_evaluation(root, inference=TEST_INFERENCE)


def test_missing_training_file_for_one_base_leaves_nan_and_test_columns_unchanged(
    artifact_root: Path, artifact_root_no_train: Path
) -> None:
    (artifact_root / "dlo_ahss_t1" / PREDICTIONS_TRAIN_FILE).unlink()

    ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)
    ev.run_evaluation(artifact_root_no_train, inference=TEST_INFERENCE)

    model = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.MODEL_TABLE}.parquet")
    row = model[model["training_base"] == "dlo_ahss_t1"].iloc[0]
    assert pd.isna(row["n_train"])
    assert pd.isna(row["train_balanced_accuracy"])
    assert pd.isna(row["generalization_gap_balanced_accuracy"])

    level = pd.read_parquet(artifact_root / POOLED_SUBDIR / f"{ev.LEVEL_TABLE}.parquet")
    dlo_all = level[(level["level"] == LEVEL_DLO) & (level[MATERIAL_GROUP_COL] == ev.ALL_MATERIALS)].iloc[0]
    dlo_ahss = level[(level["level"] == LEVEL_DLO) & (level[MATERIAL_GROUP_COL] == "ahss")].iloc[0]
    dlo_phs = level[(level["level"] == LEVEL_DLO) & (level[MATERIAL_GROUP_COL] == "phs")].iloc[0]
    dm_all = level[(level["level"] == LEVEL_DM) & (level[MATERIAL_GROUP_COL] == ev.ALL_MATERIALS)].iloc[0]
    dhi_all = level[(level["level"] == LEVEL_DHI) & (level[MATERIAL_GROUP_COL] == ev.ALL_MATERIALS)].iloc[0]

    assert pd.isna(dlo_all["train_balanced_accuracy"])
    assert pd.isna(dlo_all["generalization_gap_balanced_accuracy"])
    assert pd.isna(dlo_ahss["train_balanced_accuracy"])
    assert pd.notna(dlo_phs["train_balanced_accuracy"])
    assert pd.notna(dm_all["train_balanced_accuracy"])
    assert pd.notna(dhi_all["train_balanced_accuracy"])

    non_train_model_columns = [
        column
        for column in model.columns
        if column != "n_train" and not column.startswith(("train_", "generalization_gap_"))
    ]
    with_train_model = model[non_train_model_columns]
    without_train_model = pd.read_parquet(artifact_root_no_train / POOLED_SUBDIR / f"{ev.MODEL_TABLE}.parquet")[
        non_train_model_columns
    ]
    pd.testing.assert_frame_equal(with_train_model, without_train_model)

    non_train_level_columns = [
        column for column in level.columns if not column.startswith(("train_", "generalization_gap_"))
    ]
    with_train_level = level[non_train_level_columns]
    without_train_level = pd.read_parquet(artifact_root_no_train / POOLED_SUBDIR / f"{ev.LEVEL_TABLE}.parquet")[
        non_train_level_columns
    ]
    pd.testing.assert_frame_equal(with_train_level, without_train_level)


def test_summary_json_carries_the_train_and_generalization_gap_blocks_per_level(artifact_root: Path) -> None:
    summary = ev.run_evaluation(artifact_root, inference=TEST_INFERENCE)

    level_records = summary[ev.LEVEL_TABLE]
    assert level_records
    for record in level_records:
        assert "train_balanced_accuracy" in record
        assert "generalization_gap_balanced_accuracy" in record
        assert pd.notna(record["generalization_gap_balanced_accuracy"])

    model_records = summary[ev.MODEL_TABLE]
    assert model_records
    for record in model_records:
        assert "n_train" in record
        assert "train_balanced_accuracy" in record
        assert pd.notna(record["n_train"])


@pytest.fixture
def one_base_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    y_true = np.array([0, 1, 2, 3, 0, 1])
    train_true = np.array([0, 1, 2, 3])
    return (
        prediction_frame(np.arange(len(y_true)), y_true, np.array([0, 1, 2, 3, 1, 1])),
        prediction_frame(np.arange(TRAIN_ID_OFFSET, TRAIN_ID_OFFSET + len(train_true)), train_true, train_true),
    )


def counting_metrics_record(monkeypatch: pytest.MonkeyPatch) -> Mock:
    counted = Mock(wraps=ev.metrics_record)
    monkeypatch.setattr(ev, "metrics_record", counted)
    return counted


def test_model_table_builds_test_train_and_generalization_gap_columns_in_one_pass(
    one_base_frames: tuple[pd.DataFrame, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    frame, train_frame = one_base_frames
    frames, frames_train = {"dhi": frame}, {"dhi": train_frame}
    confusions = ev.model_confusions(frames)

    counted = counting_metrics_record(monkeypatch)
    table = ev.model_table(frames, confusions, frames_train)

    assert counted.call_count == 2
    row = table.iloc[0]
    assert row["balanced_accuracy"] == pytest.approx(
        aggregate_metrics_from_confusion_matrix(confusions["dhi"])["balanced_accuracy"]
    )
    assert row["train_balanced_accuracy"] == pytest.approx(1.0)
    assert row["generalization_gap_balanced_accuracy"] == pytest.approx(
        row["train_balanced_accuracy"] - row["balanced_accuracy"]
    )
    assert row["n_train"] == len(train_frame)


def test_level_table_builds_test_train_and_generalization_gap_columns_in_one_pass(
    one_base_frames: tuple[pd.DataFrame, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    frame, train_frame = one_base_frames
    key = (LEVEL_DHI, ev.ALL_MATERIALS)
    groups = {key: [frame]}
    pooled = {key: ev.confusion_from_predictions(frame)}
    pooled_train = {key: ev.confusion_from_predictions(train_frame)}

    counted = counting_metrics_record(monkeypatch)
    table = ev.level_table(groups, pooled, pooled_train)

    assert counted.call_count == 2
    row = table.iloc[0]
    assert row["train_balanced_accuracy"] == pytest.approx(1.0)
    assert row["generalization_gap_balanced_accuracy"] == pytest.approx(
        row["train_balanced_accuracy"] - row["balanced_accuracy"]
    )
    assert "n_train" not in table.columns

    empty = ev.level_table(groups, pooled, {})
    assert pd.isna(empty.iloc[0]["train_balanced_accuracy"])
    assert pd.isna(empty.iloc[0]["generalization_gap_balanced_accuracy"])


def test_model_table_rejects_a_training_side_without_a_test_side(
    one_base_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _frame, train_frame = one_base_frames

    with pytest.raises(ValueError, match="dhi"):
        ev.model_table({}, {}, {"dhi": train_frame})


def test_level_table_rejects_a_training_matrix_without_a_level_group(
    one_base_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _frame, train_frame = one_base_frames
    key = (LEVEL_DHI, ev.ALL_MATERIALS)

    with pytest.raises(ValueError, match=LEVEL_DHI):
        ev.level_table({}, {}, {key: ev.confusion_from_predictions(train_frame)})


THREE_CLASSES = tuple(name for name in FOUR_CLASSES if name != CRITICAL_ERROR_LABEL)
EMPTY_CRITICAL_ERROR_MATRIX = np.array([[8, 2, 0, 0], [1, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 4]])
CRITICAL_ERROR_TAG = safe_class_name(CRITICAL_ERROR_LABEL)


def write_training_base_classes(root: Path, classes: tuple[str, ...], names: list[str] | None = None) -> None:
    for training_base_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if names is not None and training_base_dir.name not in names:
            continue
        train_path = training_base_dir / PREDICTIONS_TRAIN_FILE
        write_training_base_tree(
            training_base_dir,
            pd.read_parquet(training_base_dir / PREDICTIONS_FILE),
            manifest={"classes": list(classes)},
            predictions_train=pd.read_parquet(train_path) if train_path.exists() else None,
        )


def strip_critical_error(root: Path) -> None:
    for path in sorted(root.glob(f"*/{PREDICTIONS_FILE}")):
        frame = pd.read_parquet(path)
        frame = frame[frame["y_true"] != ev.CRITICAL_ERROR_INDEX].reset_index(drop=True)
        frame.loc[frame["y_pred"] == ev.CRITICAL_ERROR_INDEX, "y_pred"] = 0
        frame.to_parquet(path, index=False)


def test_class_restriction_leaves_balanced_accuracy_mcc_and_recall_untouched() -> None:
    four = ev.metrics_record(EMPTY_CRITICAL_ERROR_MATRIX)
    three = ev.metrics_record(EMPTY_CRITICAL_ERROR_MATRIX, ev.class_indices(THREE_CLASSES))

    assert three["balanced_accuracy"] == pytest.approx(four["balanced_accuracy"])
    assert three["mcc"] == pytest.approx(four["mcc"])
    assert three["n_test"] == four["n_test"]
    for name in THREE_CLASSES:
        tag = safe_class_name(name)
        assert three[f"recall_{tag}"] == pytest.approx(four[f"recall_{tag}"])


def test_class_restriction_averages_f1_macro_over_the_three_present_classes() -> None:
    three = ev.metrics_record(EMPTY_CRITICAL_ERROR_MATRIX, ev.class_indices(THREE_CLASSES))
    four = ev.metrics_record(EMPTY_CRITICAL_ERROR_MATRIX)

    per_class = [three[f"f1_{safe_class_name(name)}"] for name in THREE_CLASSES]
    assert three["f1_macro"] == pytest.approx(float(np.mean(per_class)))
    assert four["f1_macro"] == pytest.approx(three["f1_macro"] * len(THREE_CLASSES) / len(FOUR_CLASSES))


def test_model_table_rejects_a_training_file_with_rows_of_a_dropped_class(
    one_base_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    frame, train_frame = one_base_frames
    frames, frames_train = {"dhi": frame}, {"dhi": train_frame}

    with pytest.raises(ValueError, match="dhi"):
        ev.model_table(frames, ev.model_confusions(frames), frames_train, ev.class_indices(THREE_CLASSES))


def test_class_restriction_leaves_the_columns_of_the_dropped_class_empty() -> None:
    three = ev.metrics_record(EMPTY_CRITICAL_ERROR_MATRIX, ev.class_indices(THREE_CLASSES))

    assert set(three) == set(ev.metrics_record(EMPTY_CRITICAL_ERROR_MATRIX))
    for prefix in ("recall", "precision", "f1", "support"):
        assert three[f"{prefix}_{CRITICAL_ERROR_TAG}"] is None


def test_a_tree_without_classes_in_the_manifest_reads_as_a_four_class_tree(artifact_root: Path) -> None:
    assert ev.tree_classes(artifact_root, ["dhi"]) == tuple(FOUR_CLASSES)


def test_tree_classes_reads_the_list_from_the_training_base_manifests(artifact_root: Path) -> None:
    write_training_base_classes(artifact_root, THREE_CLASSES)

    assert ev.tree_classes(artifact_root, ["dhi", "dm_ahss"]) == THREE_CLASSES


def test_mixed_class_lists_in_one_tree_are_rejected(artifact_root: Path) -> None:
    write_training_base_classes(artifact_root, THREE_CLASSES, names=["dhi"])

    with pytest.raises(ValueError, match="mixed class lists"):
        ev.tree_classes(artifact_root, ["dhi", "dm_ahss"])


def test_run_evaluation_on_a_three_class_tree_averages_over_three_classes(artifact_root_no_train: Path) -> None:
    strip_critical_error(artifact_root_no_train)
    write_training_base_classes(artifact_root_no_train, THREE_CLASSES)

    ev.run_evaluation(artifact_root_no_train, inference=TEST_INFERENCE)
    level = pd.read_parquet(artifact_root_no_train / POOLED_SUBDIR / f"{ev.LEVEL_TABLE}.parquet")
    dhi = level[(level["level"] == LEVEL_DHI) & (level[MATERIAL_GROUP_COL] == ev.ALL_MATERIALS)].iloc[0]

    per_class = [dhi[f"f1_{safe_class_name(name)}"] for name in THREE_CLASSES]
    assert dhi["f1_macro"] == pytest.approx(float(np.mean(per_class)))
    assert pd.isna(dhi[f"recall_{CRITICAL_ERROR_TAG}"])
    assert pd.isna(dhi[f"support_{CRITICAL_ERROR_TAG}"])


def test_run_evaluation_on_a_three_class_tree_writes_an_empty_critical_error_table(
    artifact_root_no_train: Path,
) -> None:
    strip_critical_error(artifact_root_no_train)
    write_training_base_classes(artifact_root_no_train, THREE_CLASSES)

    ev.run_evaluation(artifact_root_no_train, inference=TEST_INFERENCE)

    table = pd.read_parquet(artifact_root_no_train / POOLED_SUBDIR / f"{ev.DLO_CRITICAL_ERROR_TABLE}.parquet")
    assert table.empty
