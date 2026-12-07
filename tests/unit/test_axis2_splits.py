from __future__ import annotations

import numpy as np

from lib.splits.axis2.subsample_creation import axis2_subsample_dir, create_axis2_subsamples, size_dir
from lib.splits.axis2.val_creation import VAL_FILE, VAL_SUBDIR, create_axis2_val
from lib.splits.subsample import SUBSAMPLE_FILE, proportional_subsample

CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
COUNTS = {0: 50, 1: 20, 2: 900, 3: 30}
Y_TRAIN = np.concatenate([np.full(n, label) for label, n in COUNTS.items()])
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
CE_CODE = CLASSES_RAW.index("Critical Error")
VAL_SIZE = 100
EXCLUDE_SIZE = 700
SIZES = (60, 150, 300)


def val_local_indices():
    return proportional_subsample(np.arange(N_TRAIN), Y_TRAIN, VAL_SIZE, SEED)


def make_subsamples(tmp_path):
    return create_axis2_subsamples(
        X_TRAIN, Y_TRAIN, POINT_TRAIN, SPLIT_META, val_local_indices(), tmp_path, train_sizes=SIZES, seed=SEED
    )


def read_members(tmp_path, size):
    with np.load(size_dir(axis2_subsample_dir(tmp_path), size) / SUBSAMPLE_FILE) as archive:
        return {k: archive[k] for k in archive}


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


def test_val_disjoint_from_excluded_indices(tmp_path):
    create_axis2_val(
        X_TRAIN, Y_TRAIN, POINT_TRAIN, SPLIT_META, tmp_path, val_size=VAL_SIZE, seed=SEED, exclude_size=EXCLUDE_SIZE
    )
    with np.load(tmp_path / VAL_SUBDIR / VAL_FILE) as archive:
        val_local = set(archive["local_indices"].tolist())
    excluded = set(proportional_subsample(np.arange(N_TRAIN), Y_TRAIN, EXCLUDE_SIZE, SEED).tolist())
    assert val_local.isdisjoint(excluded)
