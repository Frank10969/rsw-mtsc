from __future__ import annotations

import numpy as np
import pytest

from lib.evaluation.metrics import class_averaged_brier, classwise_ece
from lib.evaluation.seed_metrics import SEED_AGG_KEYS, aggregate_seed_metrics
from lib.feature_extraction import N_CATCH22_FEATURES, extract_catch22
from lib.tensors import TimeSeriesScaler


def scaled_reference(X: np.ndarray) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    out = np.zeros(X.shape, dtype=np.float32)
    for channel in range(X.shape[1]):
        values = X64[:, channel, :]
        out[:, channel, :] = ((values - values.mean()) / values.std()).astype(np.float32)
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("n_samples", [1, 5])
def test_scaler_standardizes_each_channel_over_samples_and_time(dtype: type, order: str, n_samples: int) -> None:
    X = np.random.default_rng(0).normal(size=(n_samples, 3, 7)).astype(dtype)
    X = np.asarray(X * np.array([1.0, 5.0, 10.0], dtype=dtype)[None, :, None] + 2, dtype=dtype, order=order)

    scaler = TimeSeriesScaler()
    result = scaler.fit(X).transform(X)

    assert result.dtype == np.float32
    assert result.shape == X.shape
    np.testing.assert_allclose(result, scaled_reference(X), rtol=1e-5, atol=1e-6)
    assert scaler.n_channels == 3
    assert scaler.scalers is not None
    assert len(scaler.scalers) == 3
    np.testing.assert_array_equal(TimeSeriesScaler().fit_transform(X), result)


def test_scaler_gives_the_same_result_for_c_and_fortran_order() -> None:
    X = np.random.default_rng(1).normal(size=(4, 2, 6))

    first = TimeSeriesScaler().fit_transform(np.ascontiguousarray(X))
    second = TimeSeriesScaler().fit_transform(np.asfortranarray(X))

    np.testing.assert_array_equal(first, second)


def test_scaler_refuses_to_transform_before_fit() -> None:
    with pytest.raises(ValueError, match=r"Scaler not fitted\. Call fit\(\) first\."):
        TimeSeriesScaler().transform(np.zeros((1, 1, 2)))


def series(n_samples: int, n_channels: int = 2, length: int = 30) -> np.ndarray:
    return np.random.default_rng(2).normal(size=(n_samples, n_channels, length))


def test_catch22_rows_follow_the_sample_order_and_group_by_channel() -> None:
    X = series(5)

    features, names = extract_catch22(X, channel_names=["first", "second"], n_jobs=1)
    single, _ = extract_catch22(X[3:4], channel_names=["first", "second"], n_jobs=1)

    assert features.shape == (5, 2 * N_CATCH22_FEATURES)
    assert len(names) == 2 * N_CATCH22_FEATURES
    assert names[0].startswith("first")
    assert names[N_CATCH22_FEATURES].startswith("second")
    np.testing.assert_array_equal(features[3:4], single)
    assert np.isfinite(features).all()


def test_catch22_treats_two_dimensional_input_as_one_channel() -> None:
    X = series(3, 1)

    flat, flat_names = extract_catch22(X[:, 0, :], n_jobs=1)
    cube, cube_names = extract_catch22(X, n_jobs=1)

    np.testing.assert_array_equal(flat, cube)
    assert flat_names == cube_names


def test_catch22_without_samples_gives_an_empty_feature_matrix() -> None:
    features, names = extract_catch22(np.zeros((0, 2, 30)), n_jobs=1)

    assert features.shape == (0, 2 * N_CATCH22_FEATURES)
    assert len(names) == 2 * N_CATCH22_FEATURES


def test_catch22_rejects_other_dimensions() -> None:
    with pytest.raises(ValueError, match=r"Expected 2D or 3D array, got shape \(5,\)"):
        extract_catch22(np.zeros(5), n_jobs=1)


def test_catch22_replaces_non_finite_inputs_and_outputs_by_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    pycatch22 = pytest.importorskip("pycatch22")
    seen: list[list[float]] = []

    def fake_catch22_all(values: list[float]) -> dict[str, list[float]]:
        seen.append(values)
        if len(seen) == 2:
            raise RuntimeError("extraction failed")
        out = [float(index) for index in range(N_CATCH22_FEATURES)]
        out[0], out[1], out[2] = np.nan, np.inf, -np.inf
        return {"values": out}

    monkeypatch.setattr(pycatch22, "catch22_all", fake_catch22_all)
    X = np.array([[[1.0, np.nan, np.inf, -np.inf], [1.0, 2.0, 3.0, 4.0]]])

    features, _ = extract_catch22(X, n_jobs=1)

    assert seen[0] == [1.0, 0.0, 0.0, 0.0]
    expected_first = np.arange(N_CATCH22_FEATURES, dtype=float)
    expected_first[:3] = 0.0
    np.testing.assert_array_equal(features[0, :N_CATCH22_FEATURES], expected_first)
    np.testing.assert_array_equal(features[0, N_CATCH22_FEATURES:], np.zeros(N_CATCH22_FEATURES))


@pytest.mark.parametrize("metric", [classwise_ece, class_averaged_brier])
def test_calibration_metrics_reject_wrong_shapes_with_value_errors(metric) -> None:
    with pytest.raises(ValueError, match=r"y_proba must be 2-D \(n_samples, n_classes\), got shape \(3,\)"):
        metric(np.array([0, 1, 0]), np.array([0.5, 0.5, 0.5]))
    with pytest.raises(ValueError, match=r"y_true must have length n_samples=3, got shape \(2,\)"):
        metric(np.array([0, 1]), np.full((3, 2), 0.5))


def test_calibration_metrics_accept_plain_lists() -> None:
    y_true = [0, 1, 1, 0]
    proba = [[0.75, 0.25], [0.25, 0.75], [0.5, 0.5], [0.5, 0.5]]

    assert classwise_ece(y_true, proba) == classwise_ece(np.array(y_true), np.array(proba))
    assert class_averaged_brier(y_true, proba) == class_averaged_brier(np.array(y_true), np.array(proba))


def seed_record(offset: float) -> dict[str, object]:
    record: dict[str, object] = {"model": "demo", "n_train": 8}
    for index, key in enumerate(SEED_AGG_KEYS):
        record[key] = offset + index
    return record


def test_seed_aggregation_adds_mean_and_std_in_key_order() -> None:
    result = aggregate_seed_metrics([seed_record(1.0), seed_record(3.0)], (40, 41))

    expected_keys = ["model", "n_train", *SEED_AGG_KEYS]
    for key in SEED_AGG_KEYS:
        expected_keys += [f"{key}_mean", f"{key}_std"]
    expected_keys += ["seeds", "per_seed"]
    assert list(result) == expected_keys
    for index, key in enumerate(SEED_AGG_KEYS):
        assert result[key] == 2.0 + index
        assert result[f"{key}_mean"] == 2.0 + index
        assert result[f"{key}_std"] == 1.0
    assert result["seeds"] == [40, 41]
    assert result["per_seed"] == [
        {key: 1.0 + index for index, key in enumerate(SEED_AGG_KEYS)},
        {key: 3.0 + index for index, key in enumerate(SEED_AGG_KEYS)},
    ]
    assert result["model"] == "demo"
