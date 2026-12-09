from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lib.splits.axis2 import subsample_creation, val_creation
from lib.splits.axis2.subsample_creation import (
    axis2_output_dir,
    axis2_subsample_dir,
    load_axis2_subsample,
    size_dir,
    subsample_npz_path,
)
from lib.splits.axis2.val_creation import VAL_FILE, load_axis2_val, load_val_indices, val_dir

CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
COUNTS = (50, 20, 900, 30)
Y_TRAIN = np.concatenate([np.full(count, label) for label, count in enumerate(COUNTS)])
N_TRAIN = len(Y_TRAIN)
POINTS = np.array([f"p{index % 7}" for index in range(N_TRAIN)])
SEED = 42
VAL_SIZE = 100
SIZES = (60, 150)


@pytest.fixture
def split_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(val_creation, "configure_root", lambda **kwargs: None)
    monkeypatch.setattr(subsample_creation, "configure_root", lambda **kwargs: None)
    directory = tmp_path / "split"
    directory.mkdir()
    X = np.arange(N_TRAIN, dtype=np.float32)[:, None, None] * np.ones((1, 3, 4), dtype=np.float32)
    np.savez(directory / "train.npz", X=X, y=Y_TRAIN, point=POINTS, indices=np.arange(N_TRAIN))
    meta = {
        "dataset_name": "synthetic",
        "classes_raw": CLASSES_RAW,
        "priors_global": {str(label): count / N_TRAIN for label, count in enumerate(COUNTS)},
        "n_samples": 2 * N_TRAIN,
    }
    (directory / "split_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return directory


def read_meta(directory: Path) -> dict:
    return json.loads((directory / "split_meta.json").read_text(encoding="utf-8"))


@pytest.fixture
def axis2_dir(split_dir: Path, tmp_path: Path) -> Path:
    output_dir = tmp_path / "axis2"
    X = np.load(split_dir / "train.npz")["X"]
    val_creation.create_axis2_val(X, Y_TRAIN, POINTS, read_meta(split_dir), output_dir, VAL_SIZE, SEED, exclude_size=0)
    subsample_creation.main(
        [
            "--split-dir",
            str(split_dir),
            "--output-dir",
            str(output_dir),
            "--train-sizes",
            *map(str, SIZES),
            "--seed",
            str(SEED),
        ]
    )
    return output_dir


def test_validation_command_reads_the_split_and_writes_the_set(split_dir: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / "cli"

    val_creation.main(["--split-dir", str(split_dir), "--output-dir", str(output_dir), "--val-size", str(VAL_SIZE)])

    assert sorted(path.name for path in val_dir(output_dir).iterdir()) == ["class_distribution.json", "val.npz"]


def test_validation_set_is_written_with_its_class_distribution(axis2_dir: Path) -> None:
    X, y, point, local = load_axis2_val(axis2_dir)

    assert X.shape == (len(y), 3, 4)
    assert len(y) == VAL_SIZE
    assert point.dtype.kind == "U"
    assert list(point) == list(POINTS[local])
    np.testing.assert_array_equal(y, Y_TRAIN[local])
    np.testing.assert_array_equal(X[:, 0, 0], local.astype(np.float32))
    distribution = json.loads((val_dir(axis2_dir) / "class_distribution.json").read_text(encoding="utf-8"))
    assert distribution["dataset"] == "synthetic"


def test_validation_indices_are_read_without_the_curves(axis2_dir: Path) -> None:
    local = load_val_indices(axis2_dir)

    np.testing.assert_array_equal(local, load_axis2_val(axis2_dir)[3])
    assert local.dtype.kind == "i"


def test_subsamples_are_nested_and_disjoint_from_the_validation_set(axis2_dir: Path) -> None:
    val_local = set(load_val_indices(axis2_dir).tolist())
    loaded = {size: load_axis2_subsample(size, output_dir=axis2_dir) for size in SIZES}

    for size, (X, y, point, local) in loaded.items():
        assert len(y) == size
        assert point.dtype.kind == "U"
        assert not val_local & set(local.tolist())
        np.testing.assert_array_equal(y, Y_TRAIN[local])
        np.testing.assert_array_equal(X[:, 0, 0], local.astype(np.float32))
    assert set(loaded[SIZES[0]][3].tolist()) <= set(loaded[SIZES[1]][3].tolist())


def test_default_directory_follows_the_data_folder(
    axis2_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    default_dir = axis2_output_dir()
    (default_dir / "val").mkdir(parents=True)
    (default_dir / "val" / VAL_FILE).write_bytes((axis2_dir / "val" / VAL_FILE).read_bytes())

    assert load_axis2_val()[1].shape == (VAL_SIZE,)


def test_missing_validation_set_is_reported_with_its_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as first:
        load_axis2_val(tmp_path)
    with pytest.raises(FileNotFoundError) as second:
        load_val_indices(tmp_path)

    message = (
        f"Axis 2 external validation set not found at {val_dir(tmp_path) / VAL_FILE}. Create it first: "
        "python -m lib.splits.axis2.val_creation"
    )
    assert str(first.value) == str(second.value) == message


def test_missing_subsample_is_reported_with_its_size(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as error:
        load_axis2_subsample(SIZES[0], output_dir=tmp_path)

    assert str(error.value) == (
        f"Axis 2 subsample n={SIZES[0]} not found at {subsample_npz_path(SIZES[0], tmp_path)}. Create it first: "
        "python -m lib.splits.axis2.subsample_creation"
    )
    assert size_dir(axis2_subsample_dir(tmp_path), SIZES[0]).parent.name == "subsamples"
