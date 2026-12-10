from __future__ import annotations

import numpy as np
import pytest

from lib.feature_extraction import N_CATCH22_FEATURES, extract_catch22_sample

RAW_VALUES = [np.nan, np.inf, -np.inf, -0.0, 0.0, 1, 2, -3.5, *range(N_CATCH22_FEATURES - 8)]


@pytest.fixture
def fake_catch22(monkeypatch: pytest.MonkeyPatch) -> list[list[float]]:
    pycatch22 = pytest.importorskip("pycatch22")
    seen: list[list[float]] = []

    def fake_catch22_all(values: list[float]) -> dict[str, list[float]]:
        seen.append(values)
        if len(seen) == 3:
            raise RuntimeError("extraction failed")
        return {"values": RAW_VALUES}

    monkeypatch.setattr(pycatch22, "catch22_all", fake_catch22_all)
    return seen


def test_non_finite_outputs_become_zero_and_finite_outputs_keep_their_values(fake_catch22: list) -> None:
    row = extract_catch22_sample(np.zeros((1, 6)))

    expected = np.array(RAW_VALUES, dtype=float)
    expected[:3] = 0.0
    np.testing.assert_array_equal(row, expected)
    assert np.signbit(row[3]) and not np.signbit(row[4])
    assert row.dtype == np.float64
    assert row.shape == (N_CATCH22_FEATURES,)


def test_channel_features_are_grouped_in_channel_order_and_non_finite_inputs_become_zero(fake_catch22: list) -> None:
    sample = np.array([[1.0, np.nan, np.inf, -np.inf], [2.0, 3.0, -0.0, 4.0]])

    row = extract_catch22_sample(sample)

    assert fake_catch22 == [[1.0, 0.0, 0.0, 0.0], [2.0, 3.0, -0.0, 4.0]]
    assert row.shape == (2 * N_CATCH22_FEATURES,)
    np.testing.assert_array_equal(row[:N_CATCH22_FEATURES], row[N_CATCH22_FEATURES:])


def test_a_failing_channel_keeps_zero_features_without_changing_the_others(fake_catch22: list) -> None:
    sample = np.arange(3 * 5, dtype=float).reshape(3, 5)

    row = extract_catch22_sample(sample)

    assert len(fake_catch22) == 3
    assert np.count_nonzero(row[:N_CATCH22_FEATURES]) > 0
    np.testing.assert_array_equal(row[N_CATCH22_FEATURES : 2 * N_CATCH22_FEATURES], row[:N_CATCH22_FEATURES])
    np.testing.assert_array_equal(row[2 * N_CATCH22_FEATURES :], np.zeros(N_CATCH22_FEATURES))
