from __future__ import annotations

import numpy as np
import pytest

from axes.axis1_preprocessing.core import pipelines
from lib.data_loading import N_TIMEPOINTS
from lib.tensors import TimeSeriesScaler
from tests.unit.axis1_fakes import N_CHANNELS, make_split

N_CASES = 40
TRIMMED_LENGTH = 550


def test_all_pipelines_dispatch_and_preserve_length_semantics():
    X, _, points = make_split(N_CASES, np.random.default_rng(0))
    for pipeline_id in pipelines.PIPELINE_IDS:
        X_train_t, X_test_t, _ = pipelines.transform_train_test(pipeline_id, X, X, points, points)
        trim, _ = pipelines.PIPELINE_LEVELS[pipeline_id]
        expected_len = N_TIMEPOINTS if trim == "pad" else TRIMMED_LENGTH
        assert X_train_t.shape == (N_CASES, N_CHANNELS, expected_len)
        assert X_test_t.shape == (N_CASES, N_CHANNELS, expected_len)


def test_pad_global_z_is_untrimmed_standard_scaling():
    X, _, _ = make_split(N_CASES, np.random.default_rng(0))
    got, _, _ = pipelines.transform_train_test("pad_global_z", X, X, None, None)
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
    assert effects["trim_main_effect"]["effect"] == pytest.approx(0.02)
    assert effects["trim_main_effect"]["noise"] == pytest.approx(0.004)
    for norm in pipelines.EFFECT_NORMS:
        assert effects["norm_main_effects"][norm]["effect"] == pytest.approx(norm_delta[norm])
        assert effects["trim_x_norm_interactions"][norm]["effect"] == pytest.approx(0.0, abs=1e-9)
    assert len(effects["pipelines"]) == 8
