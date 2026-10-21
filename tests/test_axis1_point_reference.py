from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, recall_score

from axes.axis1_preprocessing import point_reference
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE

CLASS_NAMES = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
BURNT, CRITICAL, OK, SURFACE = range(len(CLASS_NAMES))


def write_run(root: Path) -> Path:
    sub_point = np.array(["P1", "P1", "P1", "P2", "P2", "P3", "P3", "P3", "P3"])
    sub_y = np.array([SURFACE, SURFACE, OK, BURNT, OK, OK, OK, OK, OK])
    test_point = np.array(["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"])
    test_y = np.array([SURFACE, OK, BURNT, CRITICAL, OK, SURFACE, OK, CRITICAL])
    split_dir = frozen_split_dir()
    split_dir.mkdir(parents=True)
    np.savez_compressed(split_dir / SPLIT_TEST_FILE, X=np.empty(0), y=test_y, point=test_point)
    (split_dir / SPLIT_META_FILE).write_text(json.dumps({"classes_raw": CLASS_NAMES}), encoding="utf-8")
    run_dir = root / "n100000_robust"
    run_dir.mkdir()
    np.savez_compressed(run_dir / SUBSAMPLE_FILE, X=np.empty(0), y=sub_y, point=sub_point)
    return run_dir


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    return write_run(tmp_path)


def test_point_reference_on_subsample(run_dir: Path) -> None:
    point_reference.write_point_reference(run_dir)

    result = json.loads((run_dir / point_reference.OUTPUT_FILE).read_text(encoding="utf-8"))
    expected = np.array([SURFACE, SURFACE, BURNT, BURNT, OK, OK, OK, OK])
    y_true = np.array([SURFACE, OK, BURNT, CRITICAL, OK, SURFACE, OK, CRITICAL])
    assert result["reference"] == "point_majority_subsample"
    metrics = result["metrics"]
    assert metrics["f1_macro"] == pytest.approx(f1_score(y_true, expected, average="macro", zero_division=0))
    assert metrics["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y_true, expected))
    assert metrics["mcc"] == pytest.approx(matthews_corrcoef(y_true, expected))
    recalls = recall_score(y_true, expected, average=None, labels=range(len(CLASS_NAMES)), zero_division=0)
    for index, name in enumerate(CLASS_NAMES):
        assert result["per_defect_group"][name]["recall"] == pytest.approx(recalls[index])
    points = result["points"]
    assert points["points_without_train_support"] == 1
    assert points["test_cases_without_train_support"] == 2
    assert points["points_with_tie"] == 1
    assert result["n_train"] == 9
    assert result["n_test"] == 8


def test_tie_break_is_alphabetical_even_if_classes_raw_is_not_sorted(run_dir: Path) -> None:
    unsorted = ["OK", "Surface Defect", "Critical Error", "Burnt Spot"]
    remap = np.array([unsorted.index(name) for name in CLASS_NAMES])
    for path in (run_dir / SUBSAMPLE_FILE, frozen_split_dir() / SPLIT_TEST_FILE):
        with np.load(path) as d:
            members = {key: d[key] for key in d.files}
        members["y"] = remap[members["y"]]
        np.savez_compressed(path, **members)
    (frozen_split_dir() / SPLIT_META_FILE).write_text(json.dumps({"classes_raw": unsorted}), encoding="utf-8")

    result = point_reference.point_reference(run_dir)

    assert result["class_names"] == CLASS_NAMES
    burnt_column = [row[BURNT] for row in result["confusion_matrix"]]
    assert sum(burnt_column) == 2
