from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes import run_reference_baselines
from lib.splits.split_bundle import frozen_split_dir

CLASSES_RAW = ["OK", "Überhitzt"]
TRAIN_ROWS = [("p0", "OK"), ("p0", "OK"), ("p1", "Überhitzt"), ("p2", "OK")]
TEST_ROWS = [("p0", "OK"), ("p1", "Überhitzt"), ("p2", "Überhitzt"), ("p3", "OK")]
JSON_FILES = ("majority_class.json", "point_majority.json")


@pytest.fixture
def baselines_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    split_dir = frozen_split_dir()
    split_dir.mkdir(parents=True)
    (split_dir / "split_meta.json").write_text(json.dumps({"classes_raw": CLASSES_RAW}), encoding="utf-8")
    np.savez(
        split_dir / "test.npz",
        point=np.array([point for point, _ in TEST_ROWS]),
        y=np.array([CLASSES_RAW.index(label) for _, label in TEST_ROWS]),
    )
    pd.DataFrame(TRAIN_ROWS, columns=["point", "defect_group"]).to_parquet(split_dir / "train_meta.parquet")
    pd.DataFrame(TEST_ROWS, columns=["point", "defect_group"]).to_parquet(split_dir / "test_meta.parquet")
    out_dir = tmp_path / "baselines"
    monkeypatch.setattr(sys, "argv", ["run_reference_baselines", "--output-dir", str(out_dir)])
    run_reference_baselines.main()
    return out_dir


@pytest.mark.parametrize("name", JSON_FILES)
def test_reference_json_is_indented_by_two_and_keeps_non_ascii_names(baselines_dir: Path, name: str) -> None:
    text = (baselines_dir / name).read_text(encoding="utf-8")

    record = json.loads(text)
    assert text == json.dumps(record, indent=2, ensure_ascii=False)
    assert "Überhitzt" in text
    assert "\\u" not in text
    assert record["class_names"] == sorted(CLASSES_RAW)


def test_reference_json_files_are_written_without_leftover_temporary_files(baselines_dir: Path) -> None:
    assert sorted(path.name for path in baselines_dir.iterdir()) == ["baselines_summary.csv", *JSON_FILES]
