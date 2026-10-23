from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("resource")

from axes.axis2_architecture_scaling.core.cell import run_cell
from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE, PROBAS_FILE
from lib.splits.axis2.subsample_creation import axis2_subsample_dir, size_dir
from lib.splits.axis2.val_creation import create_axis2_val
from lib.splits.split_bundle import SplitBundle, save_split_bundle
from lib.splits.subsample import save_subsample_npz
from models.minirocket.estimator import MiniRocketEstimator
from tests.integration.axis_smoke_support import extract_numeric_metrics

SEED = 42
CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
N_CLASSES = 4
CHANNELS = 3
SERIES_LENGTH = 32
TRAIN_SIZE = 40
N_TEST = 12
N_VAL_POOL = 80
VAL_SIZE = 40
NOISE = 0.5
TRAIN_CLASS_OFFSET, TEST_CLASS_OFFSET, VAL_CLASS_OFFSET = 0, 1, 2
N_KERNELS = 84
RTOL = 1e-6
CALIBRATION_RTOL = 1e-4
CALIBRATION_PREFIX = "posthoc_"
CALIBRATION_SUFFIXES = ("_ccv", "_posthoc")

NONDETERMINISTIC_FIELDS = {
    "train_time_s",
    "predict_time_s",
    "posthoc_time_s",
    "peak_ram_mb",
    "peak_vram_mb",
    "peak_vram_reserved_mb",
}

EXPECTED_METRICS: dict[str, float | int | None] = {
    "generalization_gap_accuracy": 0.16666666666666663,
    "generalization_gap_f1_macro": 0.1964285714285714,
    "n_test": 12,
    "n_train": 40,
    "posthoc_recall_Burnt Spot": 1.0,
    "posthoc_recall_Critical Error": 0.3333333333333333,
    "posthoc_recall_OK": 1.0,
    "posthoc_recall_Surface Defect": 1.0,
    "posthoc_temperature": 5.887959957122803,
    "posthoc_test_balanced_accuracy": 0.8333333333333333,
    "posthoc_test_f1_macro": 0.8035714285714286,
    "posthoc_test_f1_weighted": 0.8035714285714285,
    "posthoc_test_mcc": 0.8003267306650412,
    "roc_auc_macro": 0.9814814814814814,
    "roc_auc_ovo": 0.9814814814814815,
    "roc_auc_weighted": 0.9814814814814815,
    "seed": 42,
    "test_accuracy": 0.8333333333333334,
    "test_balanced_accuracy": 0.8333333333333333,
    "test_f1_macro": 0.8035714285714286,
    "test_f1_weighted": 0.8035714285714285,
    "test_mcc": 0.8003267306650412,
    "train_accuracy": 1.0,
    "train_f1_macro": 1.0,
    "train_size": 40,
}
# fmt: off
EXPECTED_INT_ARRAYS: dict[str, list[int]] = {
    "y_pred_test": [0, 2, 3, 0, 1, 2, 3, 0, 2, 2, 3, 0],
    "y_pred_test_posthoc": [0, 2, 3, 0, 1, 2, 3, 0, 2, 2, 3, 0],
    "y_test": [1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0],
    "y_val": [
        3, 0, 2, 1, 3, 3, 0, 1, 2, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 1,
        2, 0, 1, 2, 0, 3, 1, 2, 0, 2, 3, 0, 3, 0, 1, 2, 3, 1, 3, 0,
    ],
}
# fmt: on
EXPECTED_COLUMN_SUMS: dict[str, list[float]] = {
    "y_proba_test": [3.170992851257324, 2.4893569946289062, 3.1247410774230957, 3.2149088382720947],
    "y_proba_test_ccv": [3.8493927156041536, 1.2792039521318657, 3.7880134978113347, 3.0833896734620794],
    "y_proba_test_posthoc": [3.825195700353902, 1.3258900961948763, 3.765717553083217, 3.0831966503680057],
    "y_proba_val": [10.682445526123047, 9.187202453613281, 9.762760162353516, 10.367591857910156],
    "y_proba_val_ccv": [10.41796607213405, 8.839340424320767, 10.402877996151801, 10.339815550119965],
}


def curves(n: int, class_offset: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = (np.arange(n) + class_offset) % N_CLASSES
    t = np.linspace(0, 2 * np.pi, SERIES_LENGTH)
    phase = np.arange(CHANNELS)[None, :, None]
    X = np.sin((y[:, None, None] + 1) * t[None, None, :] + phase)
    X = X + NOISE * rng.standard_normal((n, CHANNELS, SERIES_LENGTH))
    return X.astype(np.float32), y


def point_ids(prefix: str, n: int) -> np.ndarray:
    return np.array([f"{prefix}{i}" for i in range(n)])


def write_cell_inputs(data_dir, split_dir) -> None:
    rng = np.random.default_rng(SEED)
    X_train, y_train = curves(TRAIN_SIZE, TRAIN_CLASS_OFFSET, rng)
    save_subsample_npz(
        X_train,
        y_train,
        point_ids("p", TRAIN_SIZE),
        np.arange(TRAIN_SIZE),
        size_dir(axis2_subsample_dir(data_dir), TRAIN_SIZE) / "subsample.npz",
    )
    X_test, y_test = curves(N_TEST, TEST_CLASS_OFFSET, rng)
    bundle = SplitBundle(
        dataset_name="synthetic",
        X_train=X_train,
        y_train=y_train,
        point_train=point_ids("p", TRAIN_SIZE),
        train_idx=np.arange(TRAIN_SIZE),
        X_test=X_test,
        y_test=y_test,
        point_test=point_ids("t", N_TEST),
        test_idx=np.arange(N_TEST),
        classes_raw=np.array(CLASSES_RAW),
    )
    save_split_bundle(split_dir, bundle, {})
    X_pool, y_pool = curves(N_VAL_POOL, VAL_CLASS_OFFSET, rng)
    split_meta = {
        "dataset_name": "synthetic",
        "classes_raw": CLASSES_RAW,
        "priors_global": {str(label): 1.0 / N_CLASSES for label in range(N_CLASSES)},
        "n_samples": N_VAL_POOL,
    }
    create_axis2_val(X_pool, y_pool, point_ids("v", N_VAL_POOL), split_meta, data_dir, VAL_SIZE, SEED, exclude_size=0)


def few_kernel_minirocket(model: str, seed: int, train_size: int) -> MiniRocketEstimator:
    return MiniRocketEstimator(n_kernels=N_KERNELS, random_state=seed, n_jobs=1)


def rtol_for(name: str) -> float:
    return CALIBRATION_RTOL if name.startswith(CALIBRATION_PREFIX) or name.endswith(CALIBRATION_SUFFIXES) else RTOL


def run_smoke(tmp_path):
    data_dir, split_dir, out_dir = tmp_path / "data", tmp_path / "split", tmp_path / "out"
    write_cell_inputs(data_dir, split_dir)
    run_cell(
        "minirocket",
        TRAIN_SIZE,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=few_kernel_minirocket,
    )
    return out_dir


def observed_metrics(out_dir) -> dict[str, float | int | None]:
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    numeric = extract_numeric_metrics(metrics)
    return {key: value for key, value in numeric.items() if key not in NONDETERMINISTIC_FIELDS}


def observed_probas(out_dir) -> tuple[dict[str, list[int]], dict[str, list[float]]]:
    with np.load(out_dir / PROBAS_FILE) as probas:
        arrays = {name: probas[name] for name in probas.files}
    int_arrays = {name: a.tolist() for name, a in arrays.items() if np.issubdtype(a.dtype, np.integer)}
    column_sums = {name: a.sum(axis=0).tolist() for name, a in arrays.items() if np.issubdtype(a.dtype, np.floating)}
    return int_arrays, column_sums


@pytest.fixture
def smoke_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return run_smoke(tmp_path)


def test_metrics_json_matches_the_frozen_values(smoke_dir):
    observed = observed_metrics(smoke_dir)

    assert set(observed) == set(EXPECTED_METRICS)
    for key, expected in EXPECTED_METRICS.items():
        if expected is None:
            assert observed[key] is None
        else:
            assert observed[key] == pytest.approx(expected, rel=rtol_for(key))


def test_probas_npz_matches_the_frozen_values(smoke_dir):
    int_arrays, column_sums = observed_probas(smoke_dir)

    assert int_arrays == EXPECTED_INT_ARRAYS
    assert set(column_sums) == set(EXPECTED_COLUMN_SUMS)
    for name, expected in EXPECTED_COLUMN_SUMS.items():
        assert column_sums[name] == pytest.approx(expected, rel=rtol_for(name))
