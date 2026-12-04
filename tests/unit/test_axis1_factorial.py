from __future__ import annotations

import numpy as np
import pytest

from axes.axis1_preprocessing.core import pipelines
from lib.preprocessing import POST_PHASE_LENGTH, PRE_PHASE_LENGTH, P2MainGlobalZ
from lib.tensors import TimeSeriesScaler
from models.minirocket.estimator import MiniRocketEstimator

N_CASES = 40
N_CHANNELS = 3
N_TIMEPOINTS = 800


def make_synthetic() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N_CASES, N_CHANNELS, N_TIMEPOINTS)).astype(np.float32)
    points = np.array([f"P{i % 8}" for i in range(N_CASES)])
    return X, points


def test_pipeline_ids_are_the_full_factorial():
    assert len(pipelines.PIPELINE_IDS) == 8
    grid = {pipelines.PIPELINE_LEVELS[pipeline_id] for pipeline_id in pipelines.PIPELINE_IDS}
    expected = {(trim, norm) for trim in pipelines.TRIM_LEVELS for norm in pipelines.NORM_LEVELS}
    assert grid == expected


def test_all_pipelines_dispatch_and_preserve_length_semantics():
    X, points = make_synthetic()
    trimmed_len = N_TIMEPOINTS - PRE_PHASE_LENGTH - POST_PHASE_LENGTH
    for pipeline_id in pipelines.PIPELINE_IDS:
        X_train_t, X_test_t, _ = pipelines.transform_train_test(pipeline_id, X, X, points, points)
        trim, _ = pipelines.PIPELINE_LEVELS[pipeline_id]
        expected_len = N_TIMEPOINTS if trim == "pad" else trimmed_len
        assert X_train_t.shape == (N_CASES, N_CHANNELS, expected_len)
        assert X_test_t.shape == (N_CASES, N_CHANNELS, expected_len)


def test_pad_global_z_is_untrimmed_standard_scaling():
    X, _ = make_synthetic()
    got, _, _ = pipelines.transform_train_test("pad_global_z", X, X, None, None)
    expected = P2MainGlobalZ(n_trim_start=0, n_trim_end=0).fit(X).transform(X)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
    reference = TimeSeriesScaler().fit(X).transform(X)
    np.testing.assert_allclose(got, reference, rtol=1e-6, atol=1e-6)


def test_compute_factorial_effects_on_additive_grid():
    base = {"pad": 0.30, "main": 0.32}
    norm_delta = {"none": 0.0, "global_z": 0.01, "instance_z": -0.02, "point_z": -0.03}
    results = []
    for pipeline_id, (trim, norm) in pipelines.PIPELINE_LEVELS.items():
        results.append(
            {
                "pipeline": pipeline_id,
                "test_f1_macro": base[trim] + norm_delta[norm],
                "test_f1_macro_std": 0.004,
            }
        )

    effects = pipelines.compute_factorial_effects(results)

    assert effects["metric"] == "test_f1_macro"
    assert abs(effects["trim_main_effect"]["effect"] - 0.02) < 1e-9
    assert abs(effects["norm_main_effects"]["global_z"]["effect"] - 0.01) < 1e-9
    assert abs(effects["norm_main_effects"]["point_z"]["effect"] - (-0.03)) < 1e-9
    for norm in ("global_z", "instance_z", "point_z"):
        assert abs(effects["trim_x_norm_interactions"][norm]["effect"]) < 1e-9
    assert abs(effects["trim_main_effect"]["noise"] - 0.004) < 1e-9
    assert len(effects["pipelines"]) == 8


def test_make_estimator_builds_minirocket_and_rejects_quant() -> None:
    estimator = pipelines.make_estimator("minirocket", 42)
    assert isinstance(estimator, MiniRocketEstimator)
    with pytest.raises(ValueError, match="quant"):
        pipelines.make_estimator("quant", 42)
