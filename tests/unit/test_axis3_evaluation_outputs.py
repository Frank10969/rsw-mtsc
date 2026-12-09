from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes.axis3_heterogeneity.core import context_scaling as cs
from axes.axis3_heterogeneity.core.evaluate import run_evaluation
from axes.axis3_heterogeneity.core.training_base_io import write_training_base_artifacts
from lib.evaluation.stats import InferenceSettings
from lib.splits.axis3 import CRITICAL_ERROR_LABEL, FOUR_CLASSES, MATERIAL_GROUPS, THICKNESS_LABELS
from tests.unit.test_axis3_evaluate import prediction_frame

PARTITION_ROWS = 12
RESAMPLES = 20
INFERENCE = InferenceSettings(n_resamples=RESAMPLES)
THREE_CLASSES = [name for name in FOUR_CLASSES if name != CRITICAL_ERROR_LABEL]
BASE_IDS = [
    "dhi",
    *[f"dm_{material}" for material in MATERIAL_GROUPS],
    *[f"dlo_{material}_{label}" for material in MATERIAL_GROUPS for label in THICKNESS_LABELS],
]
TABLE_COLUMNS = {
    "per_model_metrics": 60,
    "pooled_level_metrics": 58,
    "confusion_matrices": 9,
    "level_comparisons": 10,
    "dlo_critical_error_recall": 7,
}
SUMMARY_KEYS = [
    "class_order",
    "alpha",
    "bootstrap_resamples",
    "seed",
    "training_bases",
    "n_paired",
    "model_confusion_matrices",
    "pooled_confusion_matrices",
    "per_model_metrics",
    "pooled_level_metrics",
    "level_comparisons",
    "dlo_critical_error_recall",
    "git_commit",
    "git_clean",
]


def write_run(root: Path, present: list[int], manifest_classes: list[str] | None = None) -> None:
    generator = np.random.default_rng(5)
    partitions = {}
    next_id = 0
    for material in MATERIAL_GROUPS:
        for label in THICKNESS_LABELS:
            ids = np.arange(next_id, next_id + PARTITION_ROWS)
            next_id += PARTITION_ROWS
            partitions[(material, label)] = (ids, np.tile(present, PARTITION_ROWS // len(present)))

    def predicted(y_true: np.ndarray, rate: float) -> np.ndarray:
        y_pred = y_true.copy()
        wrong = generator.random(len(y_true)) < rate
        y_pred[wrong] = np.array(present)[(np.searchsorted(present, y_true[wrong]) + 1) % len(present)]
        return y_pred

    frames = {}
    for (material, label), (ids, y_true) in partitions.items():
        frames[f"dlo_{material}_{label}"] = (ids, y_true, 0.1)
    for material in MATERIAL_GROUPS:
        ids = np.concatenate([partitions[(material, label)][0] for label in THICKNESS_LABELS])
        y_true = np.concatenate([partitions[(material, label)][1] for label in THICKNESS_LABELS])
        frames[f"dm_{material}"] = (ids, y_true, 0.2)
    frames["dhi"] = (
        np.concatenate([value[0] for value in partitions.values()]),
        np.concatenate([value[1] for value in partitions.values()]),
        0.3,
    )
    for name, (ids, y_true, rate) in frames.items():
        manifest = {"training_base": name}
        if manifest_classes is not None:
            manifest["classes"] = manifest_classes
        write_training_base_artifacts(
            root / name, prediction_frame(ids, y_true, predicted(y_true, rate)), manifest, manifest
        )


@pytest.fixture
def four_class_run(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    write_run(root, [0, 1, 2, 3])
    return root


@pytest.fixture
def three_class_run(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    write_run(root, [0, 1, 3], THREE_CLASSES)
    return root


def test_evaluation_writes_summary_and_every_table(four_class_run: Path) -> None:
    summary = run_evaluation(four_class_run, inference=INFERENCE)

    pooled = four_class_run / "pooled"
    assert list(summary) == SUMMARY_KEYS
    assert summary["class_order"] == FOUR_CLASSES
    assert summary["training_bases"] == BASE_IDS[0:1] + BASE_IDS[1:4] + BASE_IDS[4:]
    text = (pooled / "summary.json").read_text(encoding="utf-8")
    assert list(json.loads(text)) == SUMMARY_KEYS
    assert text == json.dumps(json.loads(text), indent=2)
    assert not list(four_class_run.rglob("*.tmp"))
    for name, n_columns in TABLE_COLUMNS.items():
        table = pd.read_parquet(pooled / f"{name}.parquet")
        assert table.shape[1] == n_columns
        assert list(pd.read_csv(pooled / f"{name}.csv").columns) == list(table.columns)
    models = pd.read_parquet(pooled / "per_model_metrics.parquet")
    assert list(models["training_base"]) == summary["training_bases"]
    gap = models["generalization_gap_balanced_accuracy"]
    assert gap.isna().all()
    levels = pd.read_parquet(pooled / "pooled_level_metrics.parquet")
    assert list(zip(levels["level"], levels["material_group"], strict=True))[:4] == [
        ("D-HI", "all"),
        ("D-HI", "ahss"),
        ("D-HI", "conv_steel"),
        ("D-HI", "phs"),
    ]
    assert list(pd.read_parquet(pooled / "level_comparisons.parquet")["level_a"]) == ["D-HI", "D-HI", "D-M"]
    recall = pd.read_parquet(pooled / "dlo_critical_error_recall.parquet")
    assert sorted(recall["training_base"]) == sorted(name for name in BASE_IDS if name.startswith("dlo_"))


def test_evaluation_of_a_run_without_critical_error_follows_its_manifests(three_class_run: Path) -> None:
    summary = run_evaluation(three_class_run, inference=INFERENCE)

    pooled = three_class_run / "pooled"
    assert list(summary) == SUMMARY_KEYS
    assert summary["class_order"] == FOUR_CLASSES
    assert pd.read_parquet(pooled / "dlo_critical_error_recall.parquet").empty
    levels = pd.read_parquet(pooled / "pooled_level_metrics.parquet")
    assert levels["n_predicted_classes"].max() == len(THREE_CLASSES)
    assert levels["support_Critical_Error"].isna().all()


def test_missing_predictions_are_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no complete training base outputs in"):
        run_evaluation(tmp_path, inference=INFERENCE)


def write_draw(
    root: Path, n_rows: int, seed: int, present: list[int], classes: list[str] | None, with_overview_classes: bool
) -> Path:
    seed_dir = root / cs.context_run_name(n_rows) / f"{cs.SEED_DIR_PREFIX}{seed}"
    write_run(seed_dir, present, classes)
    overview = {
        "n_train_rows": n_rows,
        "seed": seed,
        "training_bases": [name for name in BASE_IDS if name in ("dhi", "dm_ahss", "dlo_ahss_t1", "dlo_ahss_t2")],
    }
    if with_overview_classes:
        overview["classes"] = classes
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / cs.CONTEXT_SCALING_OVERVIEW_FILE).write_text(json.dumps(overview), encoding="utf-8")
    return seed_dir


def curve_rows(frame: pd.DataFrame) -> list[tuple[str, int, int]]:
    return list(zip(frame["level"], frame["n_train_rows"], frame["n_draws"], strict=True))


def test_curve_aggregates_draws_per_level_and_size(tmp_path: Path) -> None:
    root = tmp_path / "scaling"
    sizes = (20, 40)
    for n_rows in sizes:
        for seed in (1, 2):
            write_draw(root, n_rows, seed, [0, 1, 2, 3], None, with_overview_classes=False)

    curve = cs.aggregate_context_scaling(root)

    assert list(curve.columns) == ["level", "n_train_rows", "mean", "low", "high", "n_draws"]
    assert curve_rows(curve) == [
        ("D-HI", 20, 2),
        ("D-HI", 40, 2),
        ("D-LO", 20, 2),
        ("D-LO", 40, 2),
        ("D-M", 20, 2),
        ("D-M", 40, 2),
    ]
    assert (curve["low"] <= curve["mean"]).all() and (curve["mean"] <= curve["high"]).all()


@pytest.mark.parametrize("with_overview_classes", [False, True])
def test_curve_scores_only_the_active_classes(tmp_path: Path, with_overview_classes: bool) -> None:
    root = tmp_path / "scaling"
    write_draw(root, 20, 1, [0, 1, 3], THREE_CLASSES, with_overview_classes)

    from_manifest = cs.aggregate_context_scaling(root)
    from_caller = cs.aggregate_context_scaling(root, classes=THREE_CLASSES)

    assert from_manifest.equals(from_caller)
    assert curve_rows(from_manifest) == [("D-HI", 20, 1), ("D-LO", 20, 1), ("D-M", 20, 1)]


def test_curve_takes_the_main_run_as_one_draw_d_hi_point(four_class_run: Path, tmp_path: Path) -> None:
    root = tmp_path / "scaling"
    write_draw(root, 20, 1, [0, 1, 2, 3], None, with_overview_classes=False)
    dhi_metrics = {"n_train": 50, "config": {"rows_removed_by_class": {"Burnt Spot": {"train": 5, "test": 1}}}}
    (four_class_run / "dhi" / "metrics.json").write_text(json.dumps(dhi_metrics), encoding="utf-8")

    curve = cs.aggregate_context_scaling(root, main_run_dir=four_class_run)

    main_point = curve[(curve["level"] == "D-HI") & (curve["n_draws"] == 1) & (curve["n_train_rows"] == 55)]
    assert len(main_point) == 1
    run_evaluation(four_class_run, inference=INFERENCE)
    pooled_level = pd.read_parquet(four_class_run / "pooled" / "pooled_level_metrics.parquet")
    dhi_all = pooled_level[(pooled_level["level"] == "D-HI") & (pooled_level["material_group"] == "all")]
    assert main_point["mean"].iloc[0] == pytest.approx(dhi_all["balanced_accuracy"].iloc[0], abs=0.2)


def test_main_run_without_pooled_table_is_scored_from_its_predictions(four_class_run: Path) -> None:
    (four_class_run / "dhi" / "metrics.json").write_text(json.dumps({"n_train": 50}), encoding="utf-8")

    curve = cs.aggregate_context_scaling(Path(four_class_run / "no_draws"), main_run_dir=four_class_run)

    assert curve_rows(curve) == [("D-HI", 50, 1)]
    assert 0.0 < curve["mean"].iloc[0] <= 1.0


def test_main_run_needs_a_table_or_predictions(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing pooled level table and dhi predictions"):
        cs.aggregate_context_scaling(tmp_path / "scaling", main_run_dir=tmp_path / "main")


def test_main_run_without_n_train_is_rejected(four_class_run: Path) -> None:
    (four_class_run / "dhi" / "metrics.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="missing n_train"):
        cs.aggregate_context_scaling(four_class_run / "no_draws", main_run_dir=four_class_run)


def test_draws_without_overview_or_predictions_give_no_curve(tmp_path: Path) -> None:
    root = tmp_path / "scaling"
    (root / "run" / "seed1").mkdir(parents=True)
    empty = cs.aggregate_context_scaling(root)
    (root / "run" / "seed1" / cs.CONTEXT_SCALING_OVERVIEW_FILE).write_text(
        json.dumps({"n_train_rows": 20, "seed": 1, "training_bases": ["dhi"]}), encoding="utf-8"
    )
    unfinished = cs.aggregate_context_scaling(root)

    assert (
        list(empty.columns) == list(unfinished.columns) == ["level", "n_train_rows", "mean", "low", "high", "n_draws"]
    )
    assert empty.empty and unfinished.empty


def test_a_level_with_a_missing_base_is_skipped(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "scaling"
    seed_dir = write_draw(root, 20, 1, [0, 1, 2, 3], None, with_overview_classes=False)
    for path in (seed_dir / "dlo_ahss_t2").iterdir():
        path.unlink()
    (seed_dir / "dlo_ahss_t2").rmdir()

    curve = cs.aggregate_context_scaling(root)

    assert sorted(curve["level"]) == ["D-HI", "D-M"]
    assert any("missing bases ['dlo_ahss_t2'], skipping level" in message for message in caplog.messages)


def test_run_comparison_writes_its_tables_and_summary_beside_the_pooled_tables(tmp_path: Path) -> None:
    run = tmp_path / "second"
    reference = tmp_path / "first"
    write_run(run, [0, 1, 2, 3])
    write_run(reference, [0, 1, 2, 3])

    run_evaluation(run, inference=INFERENCE, reference_dir=reference)

    comparison = run / "pooled" / "run_comparison"
    names = sorted(path.name for path in comparison.iterdir())
    summary_name = next(name for name in names if name.endswith(".json"))
    text = (comparison / summary_name).read_text(encoding="utf-8")
    summary = json.loads(text)
    assert text == json.dumps(summary, indent=2)
    assert list(summary)[:2] == ["run_a", "run_b"]
    assert (summary["run_a"], summary["run_b"]) == ("first", "second")
    assert len(names) == 7
    assert not list(run.rglob("*.tmp"))
