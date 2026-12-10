from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from axes.axis1_preprocessing import run_axis1
from axes.axis1_preprocessing.core.pipelines import PIPELINE_IDS
from axes.axis1_preprocessing.core.seed_runs import (
    EFFECT_FILES,
    PREDICTIONS_FILE,
    SEED_METRIC_KEYS,
    extend_record,
    seed_record,
)

CLASS_NAMES = ["Burnt Spot", "Critical Error", "OK"]
N_TRAIN = 12
N_TEST = 6
TRAIN_SIZE = 12
N_SEEDS = 3
METRICS = ("test_f1_macro", "test_balanced_accuracy", "test_mcc")


def pipeline_record(index: int) -> dict:
    record = {"pipeline": PIPELINE_IDS[index], "n_train": N_TRAIN, "n_test": N_TEST}
    for offset, metric in enumerate(METRICS):
        record[metric] = 0.5 + 0.01 * index + 0.1 * offset
        record[f"{metric}_std"] = 0.01 * (offset + 1)
    return record


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    run_dir = tmp_path / "run"
    for index, pipeline_id in enumerate(PIPELINE_IDS):
        pipeline_dir = run_dir / pipeline_id
        pipeline_dir.mkdir(parents=True)
        (pipeline_dir / "metrics.json").write_text(json.dumps(pipeline_record(index)), encoding="utf-8")
        np.savez(pipeline_dir / PREDICTIONS_FILE, pred_test=np.arange(N_TEST)[None, :] % len(CLASS_NAMES))
    monkeypatch.setattr(run_axis1, "plot_cross_pipeline", lambda *args: None)
    monkeypatch.setattr(run_axis1, "write_point_reference", lambda directory: None)
    return run_dir


def seed_scores(n_seeds: int) -> list[dict]:
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(n_seeds):
        y_train = rng.integers(0, len(CLASS_NAMES), N_TRAIN)
        y_test = rng.integers(0, len(CLASS_NAMES), N_TEST)
        pred_train = np.where(rng.random(N_TRAIN) < 0.7, y_train, rng.integers(0, len(CLASS_NAMES), N_TRAIN))
        pred_test = np.where(rng.random(N_TEST) < 0.7, y_test, rng.integers(0, len(CLASS_NAMES), N_TEST))
        scores.append(seed_record(y_train, pred_train, y_test, pred_test, len(CLASS_NAMES)))
    return scores


def test_write_run_files_writes_summary_and_both_f1_effect_files(run_dir: Path) -> None:
    inputs = SimpleNamespace(
        classes_raw=np.array(CLASS_NAMES),
        class_names=CLASS_NAMES,
        y_test=np.zeros(N_TEST, dtype=int),
        point_test=np.array(["p"] * N_TEST),
    )

    run_axis1.write_run_files(run_dir, inputs, TRAIN_SIZE)

    assert sorted(path.name for path in run_dir.glob("*.json")) == sorted(
        ["summary.json", "factorial_effects.json", *EFFECT_FILES.values()]
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(summary) == [
        "dataset",
        "model",
        "train_size",
        "n_train",
        "n_test",
        "n_classes",
        "class_names",
        "results",
    ]
    assert summary["train_size"] == TRAIN_SIZE
    assert summary["n_train"] == N_TRAIN
    assert summary["n_test"] == N_TEST
    assert summary["n_classes"] == len(CLASS_NAMES)
    assert summary["class_names"] == CLASS_NAMES
    assert summary["results"] == [pipeline_record(index) for index in range(len(PIPELINE_IDS))]
    default_effects = (run_dir / "factorial_effects.json").read_text(encoding="utf-8")
    assert default_effects == (run_dir / "factorial_effects_f1_macro.json").read_text(encoding="utf-8")
    assert json.loads(default_effects)["metric"] == "test_f1_macro"
    assert json.loads((run_dir / "factorial_effects_mcc.json").read_text(encoding="utf-8"))["metric"] == "test_mcc"


def test_extend_record_adds_mean_and_population_std_per_metric_in_key_order() -> None:
    scores = seed_scores(N_SEEDS)
    record = {"model": "demo", "per_seed": [{"seed": seed} for seed in range(N_SEEDS)]}
    original = copy.deepcopy(record)

    extended = extend_record(record, scores)

    expected_keys = ["model", "per_seed"]
    for key in SEED_METRIC_KEYS:
        expected_keys += [key, f"{key}_mean", f"{key}_std"]
    assert list(extended) == expected_keys
    for key in SEED_METRIC_KEYS:
        values = np.array([score[key] for score in scores], dtype=float)
        assert extended[key] == float(values.mean())
        assert extended[f"{key}_mean"] == float(values.mean())
        assert extended[f"{key}_std"] == float(values.std(ddof=0))
        assert type(extended[key]) is float
        assert type(extended[f"{key}_std"]) is float
    assert extended["per_seed"] == [{"seed": seed, **scores[seed]} for seed in range(N_SEEDS)]
    assert record == original


def test_extend_record_rejects_a_seed_count_that_differs_from_the_stored_seeds() -> None:
    record = {"per_seed": [{"seed": 0}, {"seed": 1}]}

    with pytest.raises(ValueError, match="zip"):
        extend_record(record, seed_scores(3))
