from __future__ import annotations

import numpy as np

from lib.splits.axis2.val_creation import (
    VAL_FILE,
    VAL_SUBDIR,
    create_axis2_val,
)
from lib.splits.subsample import proportional_subsample

CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]


COUNTS = {0: 50, 1: 20, 2: 900, 3: 30}


Y_TRAIN = np.concatenate([np.full(n, label) for label, n in COUNTS.items()])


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
    with np.load(output_dir / VAL_SUBDIR / VAL_FILE) as archive:
        return archive["local_indices"]


def test_val_disjoint_from_excluded_indices(tmp_path):
    make_val(tmp_path)
    val_local = set(read_val_local_indices(tmp_path).tolist())
    excluded = set(exclude_local_indices().tolist())
    assert val_local.isdisjoint(excluded)
