from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pytest

from lib.splits.axis2_val_creation import (
    VAL_FILE,
    VAL_SUBDIR,
    create_axis2_val,
    load_axis2_val,
)
from lib.splits.subsample import proportional_subsample

CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]


COUNTS = {0: 50, 1: 20, 2: 900, 3: 30}


Y_TRAIN = np.concatenate([np.full(n, c) for c, n in COUNTS.items()])


N_TRAIN = len(Y_TRAIN)


X_TRAIN = np.zeros((N_TRAIN, 3, 8), dtype=np.float32)


POINT_TRAIN = np.array([f"p{i}" for i in range(N_TRAIN)])


SPLIT_META = {
    "dataset_name": "synthetic_test",
    "classes_raw": CLASSES_RAW,
    "priors_global": {"0": 0.05, "1": 0.02, "2": 0.90, "3": 0.03},
    "n_samples": 2000,
}


SEED = 42


EXCLUDE_SIZE = 700


VAL_SIZE_TEST = 100


def exclude_local_indices():
    return proportional_subsample(np.arange(N_TRAIN), Y_TRAIN, EXCLUDE_SIZE, SEED)


def make_val(tmp_path, val_size=VAL_SIZE_TEST):
    return create_axis2_val(
        X_TRAIN,
        Y_TRAIN,
        POINT_TRAIN,
        SPLIT_META,
        tmp_path,
        val_size=val_size,
        seed=SEED,
        exclude_size=EXCLUDE_SIZE,
    )


def read_val_local_indices(output_dir):
    with np.load(output_dir / VAL_SUBDIR / VAL_FILE) as d:
        return d["local_indices"]


def test_counts_sum_to_target_size(tmp_path):
    make_val(tmp_path)
    with np.load(tmp_path / VAL_SUBDIR / VAL_FILE) as d:
        assert len(d["y"]) == VAL_SIZE_TEST
        assert d["X"].shape[0] == VAL_SIZE_TEST
        assert d["point"].shape[0] == VAL_SIZE_TEST
        assert d["local_indices"].shape[0] == VAL_SIZE_TEST


def test_fractions_approx_source_prior(tmp_path):
    distribution = make_val(tmp_path)
    val_view = distribution["val"]
    for cls, n in COUNTS.items():
        train_fraction = n / N_TRAIN
        assert val_view[CLASSES_RAW[cls]]["fraction"] == pytest.approx(train_fraction, abs=0.02)


def test_val_disjoint_from_excluded_indices(tmp_path):
    make_val(tmp_path)
    val_local = set(read_val_local_indices(tmp_path).tolist())
    excluded = set(exclude_local_indices().tolist())
    assert val_local.isdisjoint(excluded)


def test_val_indices_are_subset_of_train(tmp_path):
    make_val(tmp_path)
    val_local = read_val_local_indices(tmp_path)
    assert val_local.min() >= 0
    assert val_local.max() < N_TRAIN


def test_deterministic_across_runs(tmp_path):
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    make_val(run_a)
    make_val(run_b)
    np.testing.assert_array_equal(read_val_local_indices(run_a), read_val_local_indices(run_b))


def test_npz_schema(tmp_path):
    make_val(tmp_path)
    with np.load(tmp_path / VAL_SUBDIR / VAL_FILE) as d:
        assert set(d.keys()) == {"X", "y", "point", "local_indices"}


def test_class_distribution_artifact_complete(tmp_path):
    distribution = make_val(tmp_path)
    json_path = tmp_path / VAL_SUBDIR / "class_distribution.json"
    assert json_path.exists()
    on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    assert on_disk == distribution

    assert distribution["dataset"] == "synthetic_test"
    assert distribution["seed"] == SEED
    assert distribution["n_val"] == VAL_SIZE_TEST
    assert distribution["n_pool_remaining"] == N_TRAIN - EXCLUDE_SIZE
    for view in ("global", "source_train", "val"):
        assert set(distribution[view]) == set(CLASSES_RAW)
    assert str(EXCLUDE_SIZE) in distribution["sampling_rule"] and str(SEED) in distribution["sampling_rule"]


def test_load_axis2_val_happy_path(tmp_path):
    make_val(tmp_path)
    X, y, point, local_indices = load_axis2_val(output_dir=tmp_path)
    assert len(y) == VAL_SIZE_TEST
    assert X.shape[0] == VAL_SIZE_TEST
    assert point.shape[0] == VAL_SIZE_TEST
    assert local_indices.shape[0] == VAL_SIZE_TEST


def test_load_axis2_val_missing_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="axis2_val_creation"):
        load_axis2_val(output_dir=tmp_path)


def test_idempotent_second_call_does_not_rewrite_npz(tmp_path):
    make_val(tmp_path)
    first = read_val_local_indices(tmp_path)
    with patch("lib.splits.axis2_val_creation.save_subsample_npz") as mock_save:
        make_val(tmp_path)
    mock_save.assert_not_called()
    np.testing.assert_array_equal(first, read_val_local_indices(tmp_path))


def test_rerun_with_other_args_keeps_distribution_of_frozen_npz(tmp_path):
    make_val(tmp_path)
    frozen = read_val_local_indices(tmp_path)

    distribution = make_val(tmp_path, val_size=77)

    np.testing.assert_array_equal(frozen, read_val_local_indices(tmp_path))
    assert distribution["n_val"] == len(frozen)
    on_disk = json.loads((tmp_path / VAL_SUBDIR / "class_distribution.json").read_text(encoding="utf-8"))
    assert on_disk["n_val"] == len(frozen)
