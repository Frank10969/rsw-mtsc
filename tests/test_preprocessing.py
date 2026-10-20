from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from lib.data_loading import N_TIMEPOINTS
from lib.preprocessing import (
    MainTrimmer,
    P1RawAligner,
    P2MainGlobalZ,
    P3MainLocalZ,
    P4MainPointZ,
    nan_timeseries_mask,
)

N, C, T = 40, 3, 200


START, END = 20, 30


def make_x(seed: int = 0, loc: float = 0.0, scale: float = 1.0, n: int = N, t: int = T) -> np.ndarray:
    return np.random.default_rng(seed).normal(loc, scale, (n, C, t)).astype(np.float32)


def test_main_trimmer_shape():
    out = MainTrimmer(n_trim_start=START, n_trim_end=END).fit_transform(make_x())
    assert out.shape == (N, C, T - START - END)


def test_p1_pads_to_target_len():
    out = P1RawAligner(target_len=200).fit_transform(make_x(t=150))
    assert out.shape == (N, C, 200)
    assert np.allclose(out[:, :, 150:], 0.0)


def test_p1_truncates_to_target_len():
    out = P1RawAligner(target_len=200).fit_transform(make_x(t=250))
    assert out.shape == (N, C, 200)


def test_p1_infers_target_len_from_fit():
    out = P1RawAligner().fit_transform(make_x(t=180))
    assert out.shape == (N, C, 180)


def test_p2_trims_and_channel_z():
    out = P2MainGlobalZ(n_trim_start=START, n_trim_end=END).fit_transform(make_x(seed=3))
    assert out.shape == (N, C, T - START - END)
    assert np.allclose(out.mean(axis=(0, 2)), 0.0, atol=1e-4)
    assert np.allclose(out.std(axis=(0, 2)), 1.0, atol=1e-2)


def test_p2_fit_is_train_only():
    X_train = make_x(seed=4)
    X_test = make_x(seed=5, n=10) + 5.0
    p2 = P2MainGlobalZ(n_trim_start=START, n_trim_end=END)
    p2.fit(X_train)
    z_test = p2.transform(X_test)
    assert np.all(np.abs(z_test.mean(axis=(0, 2))) > 1.0)


def test_p2_refit_changes_params():
    x_a = make_x(seed=6, scale=1.0)
    x_b = make_x(seed=6, scale=10.0)
    probe = make_x(seed=7, n=5)
    p2 = P2MainGlobalZ(n_trim_start=START, n_trim_end=END)
    out_a = p2.fit(x_a).transform(probe)
    out_b = p2.fit(x_b).transform(probe)
    assert not np.allclose(out_a, out_b)


def test_p3_is_leakage_free_and_per_series():
    x = make_x(seed=8, loc=3.0, scale=2.0)
    p3 = P3MainLocalZ(n_trim_start=START, n_trim_end=END)
    out_full = p3.fit(x).transform(x)
    out_single = p3.transform(x[:1])
    assert np.allclose(out_full[0], out_single[0], atol=1e-5)
    assert np.allclose(out_full.mean(axis=2), 0.0, atol=1e-4)
    assert np.allclose(out_full.std(axis=2), 1.0, atol=1e-2)


def test_transformers_work_in_pipeline():
    pipe = Pipeline([("p2", P2MainGlobalZ(n_trim_start=START, n_trim_end=END))])
    out = pipe.fit(make_x(seed=9)).transform(make_x(seed=9))
    assert out.shape == (N, C, T - START - END)


def test_p4_uses_point_group_stats_not_per_instance():
    base = make_x(seed=10, n=1)
    x = np.concatenate([base + 5.0, base - 5.0], axis=0)
    pts = np.array(["A", "A"])
    out = P4MainPointZ(n_trim_start=START, n_trim_end=END).fit(x, pts).transform(x, pts)
    assert out.shape == (2, C, T - START - END)
    assert np.allclose(out.mean(axis=(0, 2)), 0.0, atol=1e-4)
    assert np.allclose(out.std(axis=(0, 2)), 1.0, atol=1e-2)
    assert np.all(np.abs(out[0].mean(axis=1)) > 0.1)


def test_p4_is_leakage_free_train_only_stats():
    X_train = make_x(seed=11, n=6)
    pts_train = np.array(["A", "A", "A", "B", "B", "B"])
    p4 = P4MainPointZ(n_trim_start=START, n_trim_end=END).fit(X_train, pts_train)
    scaler_a = p4.point_scalers_["A"]
    means_before = [s.mean_.copy() for s in scaler_a.scalers]
    scales_before = [s.scale_.copy() for s in scaler_a.scalers]

    X_test = make_x(seed=12, n=1) + 100.0
    out = p4.transform(X_test, np.array(["A"]))

    for s, mb, sb in zip(scaler_a.scalers, means_before, scales_before):
        assert np.array_equal(s.mean_, mb) and np.array_equal(s.scale_, sb)
    trimmed = X_test[:, :, START : T - END]
    assert np.allclose(out, scaler_a.transform(trimmed), atol=1e-5)
    assert p4.orphan_fallback_count_ == 0


def test_p4_orphan_falls_back_to_global():
    X_train = make_x(seed=13, n=4)
    p4 = P4MainPointZ(n_trim_start=START, n_trim_end=END).fit(X_train, np.array(["A", "A", "B", "B"]))
    X_test = make_x(seed=14, n=1)
    out = p4.transform(X_test, np.array(["Z"]))

    trimmed = X_test[:, :, START : T - END]
    assert np.allclose(out, p4.global_scaler_.transform(trimmed), atol=1e-5)
    assert p4.orphan_fallback_count_ == 1
    assert np.isclose(p4.orphan_fallback_fraction_, 1.0)


def test_p4_zero_variance_channel_maps_to_zero():
    x = np.ones((3, C, T), dtype=np.float32)
    pts = np.array(["A", "A", "A"])
    out = P4MainPointZ(n_trim_start=START, n_trim_end=END).fit(x, pts).transform(x, pts)
    assert np.allclose(out, 0.0)


SEQ_LEN = N_TIMEPOINTS


CHANNEL_COLUMNS = ["displacement", "force", "resistance"]


def make_frame(labels, seed, nan_cells=None):
    rng = np.random.default_rng(seed)
    n = len(labels)
    data = {ch: [rng.standard_normal(SEQ_LEN) for _ in range(n)] for ch in CHANNEL_COLUMNS}
    for (row, ch), _ in (nan_cells or {}).items():
        data[ch][row] = data[ch][row].copy()
        data[ch][row][0] = np.nan
    data["defect_group"] = labels
    return pd.DataFrame(data)


def test_nan_timeseries_mask_flags_rows_with_nan():
    df = make_frame(
        ["A", "B", "C", "D", "A", "B"],
        seed=7,
        nan_cells={(2, "displacement"): True, (4, "resistance"): True},
    )
    assert nan_timeseries_mask(df, CHANNEL_COLUMNS).tolist() == [False, False, True, False, True, False]
