from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pytest

from lib.splits.axis2_subsample_creation import (
    CLASS_DISTRIBUTION_FILE,
    axis2_subsample_dir,
    class_counts_fractions,
    create_axis2_subsamples,
    load_axis2_subsample,
    size_dir,
)
from lib.splits.subsample import SUBSAMPLE_FILE, proportional_subsample

CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]


COUNTS = {0: 50, 1: 20, 2: 900, 3: 30}


Y_TRAIN = np.concatenate([np.full(n, c) for c, n in COUNTS.items()])


N_TRAIN = len(Y_TRAIN)


X_TRAIN = np.zeros((N_TRAIN, 3, 8), dtype=np.float32)


POINT_TRAIN = np.array([f"p{i}" for i in range(N_TRAIN)])


SPLIT_META = {
    "dataset_name": "synthetic_test",
    "classes_raw": CLASSES_RAW,
    "priors_global": {"0": 0.04, "1": 0.01, "2": 0.92, "3": 0.03},
    "n_samples": 2000,
}


SEED = 42


def test_load_axis2_subsample_missing_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"axis2_subsample_creation"):
        load_axis2_subsample(100, output_dir=tmp_path)


def test_class_counts_fractions_empty_array_no_division_by_zero():
    result = class_counts_fractions(np.array([], dtype=int), CLASSES_RAW)
    assert all(v["count"] == 0 and v["fraction"] == 0.0 for v in result.values())


CE_CODE = CLASSES_RAW.index("Critical Error")


VAL_SIZE = 100


SIZES = (60, 150, 300)


def val_local_indices():
    return proportional_subsample(np.arange(N_TRAIN), Y_TRAIN, VAL_SIZE, SEED)


def make_subsamples(tmp_path, sizes=SIZES):
    return create_axis2_subsamples(
        X_TRAIN, Y_TRAIN, POINT_TRAIN, SPLIT_META, val_local_indices(), tmp_path, train_sizes=sizes, seed=SEED
    )


def read_members(tmp_path, size):
    with np.load(size_dir(axis2_subsample_dir(tmp_path), size) / SUBSAMPLE_FILE) as d:
        return {k: d[k] for k in d}


def pool_critical_error_count():
    pool_mask = np.ones(N_TRAIN, dtype=bool)
    pool_mask[val_local_indices()] = False
    return int((Y_TRAIN[pool_mask] == CE_CODE).sum())


def test_draws_disjoint_from_val(tmp_path):
    make_subsamples(tmp_path)
    val = set(val_local_indices().tolist())
    for size in SIZES:
        assert set(read_members(tmp_path, size)["local_indices"].tolist()).isdisjoint(val)


def test_largest_holds_all_pool_critical_errors(tmp_path):
    distribution = make_subsamples(tmp_path)
    pool_ce = pool_critical_error_count()
    assert distribution["pool_critical_error_total"] == pool_ce
    largest = max(SIZES)
    assert distribution["sizes"][str(largest)]["critical_error_counts"]["subsample"] == pool_ce
    y_largest = read_members(tmp_path, largest)["y"]
    assert int((y_largest == CE_CODE).sum()) == pool_ce


def test_nesting_smallest_subset_of_larger(tmp_path):
    make_subsamples(tmp_path)
    sets = [set(read_members(tmp_path, size)["local_indices"].tolist()) for size in sorted(SIZES)]
    assert sets[0].issubset(sets[1])
    assert sets[1].issubset(sets[2])


def test_exact_target_sizes(tmp_path):
    make_subsamples(tmp_path)
    for size in SIZES:
        assert len(read_members(tmp_path, size)["y"]) == size


def test_npz_schema(tmp_path):
    make_subsamples(tmp_path)
    assert set(read_members(tmp_path, 60).keys()) == {"X", "y", "point", "local_indices"}


def test_distribution_artifact_complete(tmp_path):
    distribution = make_subsamples(tmp_path)
    json_path = axis2_subsample_dir(tmp_path) / CLASS_DISTRIBUTION_FILE
    assert json_path.exists()
    on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    assert on_disk == distribution

    assert distribution["dataset"] == "synthetic_test"
    assert distribution["seed"] == SEED
    assert "nesting_note" in distribution and "draw_rule" in distribution
    assert distribution["n_pool_remaining"] == N_TRAIN - VAL_SIZE
    assert set(distribution["sizes"]) == {"60", "150", "300"}

    entry = distribution["sizes"]["300"]
    for key in ("train_size", "n_subsample", "global", "source_train", "subsample", "sampling_rule"):
        assert key in entry
    for view in ("global", "source_train", "subsample"):
        assert set(entry[view]) == set(CLASSES_RAW)
    for key in ("global", "source_train", "pool_remaining", "subsample"):
        assert key in entry["critical_error_counts"]


def test_loader_reads_the_boosted_draw(tmp_path):
    make_subsamples(tmp_path)
    _, y, _, local_indices = load_axis2_subsample(300, output_dir=tmp_path)
    assert len(y) == 300
    assert int((y == CE_CODE).sum()) == pool_critical_error_count()
    assert set(local_indices.tolist()).isdisjoint(set(val_local_indices().tolist()))


def test_idempotent_second_call_does_not_rewrite_npz(tmp_path):
    make_subsamples(tmp_path)
    with patch("lib.splits.axis2_subsample_creation.save_subsample_npz") as mock_save:
        create_axis2_subsamples(
            X_TRAIN, Y_TRAIN, POINT_TRAIN, SPLIT_META, val_local_indices(), tmp_path, train_sizes=SIZES, seed=SEED
        )
    mock_save.assert_not_called()
