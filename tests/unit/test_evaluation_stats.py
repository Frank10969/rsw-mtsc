from __future__ import annotations

import numpy as np
import pytest

from lib.evaluation.stats import ALPHA_DEFAULT, paired_bootstrap_difference

SAMPLE_SIZE = 200
TRUE_OFFSET = 0.3
TEST_RESAMPLES = 200


def mean_difference(values_a: np.ndarray, values_b: np.ndarray) -> float:
    return float(np.mean(values_a) - np.mean(values_b))


def constant_offset_sample() -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(7)
    values_a = generator.normal(loc=1.0, scale=0.5, size=SAMPLE_SIZE)
    return values_a, values_a - TRUE_OFFSET


def noisy_paired_sample() -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(11)
    values_a = generator.normal(loc=1.0, scale=0.5, size=SAMPLE_SIZE)
    noise = generator.normal(loc=0.0, scale=0.2, size=SAMPLE_SIZE)
    return values_a, values_a - TRUE_OFFSET + noise


def test_paired_bootstrap_is_deterministic_for_a_fixed_seed() -> None:
    values_a, values_b = noisy_paired_sample()

    first = paired_bootstrap_difference((values_a, values_b), mean_difference, seed=42, n_resamples=TEST_RESAMPLES)
    second = paired_bootstrap_difference((values_a, values_b), mean_difference, seed=42, n_resamples=TEST_RESAMPLES)

    assert first == second


def test_paired_bootstrap_seed_actually_reaches_the_resampler() -> None:
    values_a, values_b = noisy_paired_sample()

    first = paired_bootstrap_difference((values_a, values_b), mean_difference, seed=42, n_resamples=TEST_RESAMPLES)
    other = paired_bootstrap_difference((values_a, values_b), mean_difference, seed=43, n_resamples=TEST_RESAMPLES)

    assert first["ci_low"] != other["ci_low"]


def test_paired_bootstrap_brackets_the_observed_difference() -> None:
    values_a, values_b = noisy_paired_sample()

    result = paired_bootstrap_difference((values_a, values_b), mean_difference, n_resamples=TEST_RESAMPLES)

    assert result["difference"] == pytest.approx(mean_difference(values_a, values_b))
    assert result["ci_low"] < result["difference"] < result["ci_high"]
    assert result["confidence_level"] == pytest.approx(1.0 - ALPHA_DEFAULT)
    assert result["n_resamples"] == TEST_RESAMPLES


def test_paired_bootstrap_keeps_the_pairing_intact() -> None:
    values_a, values_b = constant_offset_sample()

    result = paired_bootstrap_difference((values_a, values_b), mean_difference, n_resamples=TEST_RESAMPLES)

    assert result["difference"] == pytest.approx(TRUE_OFFSET)
    assert result["standard_error"] == pytest.approx(0.0, abs=1e-12)
    assert result["ci_low"] == pytest.approx(TRUE_OFFSET)
    assert result["ci_high"] == pytest.approx(TRUE_OFFSET)
