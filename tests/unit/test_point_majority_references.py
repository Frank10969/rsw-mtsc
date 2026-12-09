from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes import run_reference_baselines
from axes.axis1_preprocessing.core import point_reference
from lib.splits.split_bundle import frozen_split_dir

CLASSES_RAW = ["OK", "Burnt Spot", "Critical Error"]
TRAIN_ROWS = (
    [("p0", "OK")] * 3
    + [("p0", "Burnt Spot")]
    + [("p1", "OK"), ("p1", "Burnt Spot")]
    + [("p2", "Critical Error")] * 2
    + [("p3", "Burnt Spot")]
)
TEST_ROWS = [
    ("p0", "OK"),
    ("p0", "Burnt Spot"),
    ("p1", "Burnt Spot"),
    ("p2", "Critical Error"),
    ("p2", "OK"),
    ("p9", "OK"),
    ("p9", "Critical Error"),
    ("p8", "Burnt Spot"),
]
RECORD_KEYS = ["reference", "n_test", "class_names", "metrics", "per_defect_group", "confusion_matrix"]
POINT_KEYS = [
    "train_points",
    "test_points",
    "points_with_tie",
    "points_without_train_support",
    "test_cases_without_train_support",
]


def point_and_label(rows: list[tuple[str, str]]) -> dict[str, np.ndarray]:
    return {
        "point": np.array([point for point, _ in rows]),
        "y": np.array([CLASSES_RAW.index(label) for _, label in rows]),
    }


@pytest.fixture
def frozen_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    split_dir = frozen_split_dir()
    split_dir.mkdir(parents=True)
    (split_dir / "split_meta.json").write_text(json.dumps({"classes_raw": CLASSES_RAW}), encoding="utf-8")
    np.savez(split_dir / "test.npz", **point_and_label(TEST_ROWS))
    pd.DataFrame(TRAIN_ROWS, columns=["point", "defect_group"]).to_parquet(split_dir / "train_meta.parquet")
    pd.DataFrame(TEST_ROWS, columns=["point", "defect_group"]).to_parquet(split_dir / "test_meta.parquet")
    return split_dir


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "run"
    directory.mkdir()
    np.savez(directory / "subsample.npz", **point_and_label(TRAIN_ROWS))
    return directory


def test_axis1_reference_scores_the_lookup_with_the_train_majority_as_fallback(
    frozen_split: Path, run_dir: Path
) -> None:
    point_reference.write_point_reference(run_dir)

    record = json.loads((run_dir / "point_majority_subsample.json").read_text(encoding="utf-8"))
    assert list(record) == [*RECORD_KEYS, "n_train", "points"]
    assert record["reference"] == "point_majority_subsample"
    assert record["n_test"] == len(TEST_ROWS)
    assert record["class_names"] == sorted(CLASSES_RAW)
    assert record["n_train"] == len(TRAIN_ROWS)
    assert list(record["points"]) == POINT_KEYS
    assert record["points"] == {
        "train_points": 4,
        "test_points": 5,
        "points_with_tie": 1,
        "points_without_train_support": 2,
        "test_cases_without_train_support": 3,
    }
    assert record["confusion_matrix"] == [[1, 0, 2], [0, 1, 1], [0, 1, 2]]
    assert list(record["metrics"])[:2] == ["accuracy", "balanced_accuracy"]


def test_reference_baselines_write_both_records_and_the_summary(
    frozen_split: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "baselines"
    monkeypatch.setattr(sys, "argv", ["run_reference_baselines", "--output-dir", str(out_dir)])

    run_reference_baselines.main()

    assert sorted(path.name for path in out_dir.iterdir()) == [
        "baselines_summary.csv",
        "majority_class.json",
        "point_majority.json",
    ]
    majority = json.loads((out_dir / "majority_class.json").read_text(encoding="utf-8"))
    point = json.loads((out_dir / "point_majority.json").read_text(encoding="utf-8"))
    assert list(majority) == ["dataset", *RECORD_KEYS]
    assert list(point) == ["dataset", *RECORD_KEYS, "points"]
    assert (majority["dataset"], point["dataset"]) == ("pooled", "pooled")
    assert (majority["reference"], point["reference"]) == ("majority_class", "point_majority")
    assert point["class_names"] == sorted(CLASSES_RAW)
    assert list(point["points"]) == POINT_KEYS
    assert point["points"] == {
        "train_points": 4,
        "test_points": 5,
        "points_with_tie": 1,
        "points_without_train_support": 2,
        "test_cases_without_train_support": 3,
    }
    summary = pd.read_csv(out_dir / "baselines_summary.csv")
    assert list(summary["reference"]) == ["majority_class", "point_majority"]
    assert list(summary.columns)[:3] == ["reference", "accuracy", "balanced_accuracy"]


def test_both_references_agree_on_the_point_majority_record(
    frozen_split: Path, run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "baselines"
    monkeypatch.setattr(sys, "argv", ["run_reference_baselines", "--output-dir", str(out_dir)])
    run_reference_baselines.main()
    point_reference.write_point_reference(run_dir)

    from_baselines = json.loads((out_dir / "point_majority.json").read_text(encoding="utf-8"))
    from_axis1 = json.loads((run_dir / "point_majority_subsample.json").read_text(encoding="utf-8"))

    assert from_baselines["confusion_matrix"] == from_axis1["confusion_matrix"]
    assert from_baselines["metrics"] == from_axis1["metrics"]
    assert from_baselines["points"] == from_axis1["points"]
