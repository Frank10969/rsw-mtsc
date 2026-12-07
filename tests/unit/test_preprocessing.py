from __future__ import annotations

import numpy as np

from lib.preprocessing import (
    P2MainGlobalZ,
    P3MainLocalZ,
    P4MainPointZ,
)

N, C, T = 40, 3, 200


START, END = 20, 30


def make_x(seed: int = 0, loc: float = 0.0, scale: float = 1.0, n: int = N, t: int = T) -> np.ndarray:
    return np.random.default_rng(seed).normal(loc, scale, (n, C, t)).astype(np.float32)


def test_p2_fit_is_train_only():
    X_train = make_x(seed=4)
    X_test = make_x(seed=5, n=10) + 5.0
    p2 = P2MainGlobalZ(n_trim_start=START, n_trim_end=END)
    p2.fit(X_train)
    z_test = p2.transform(X_test)
    assert np.all(np.abs(z_test.mean(axis=(0, 2))) > 1.0)


def test_p3_is_leakage_free_and_per_series():
    x = make_x(seed=8, loc=3.0, scale=2.0)
    p3 = P3MainLocalZ(n_trim_start=START, n_trim_end=END)
    out_full = p3.fit(x).transform(x)
    out_single = p3.transform(x[:1])
    assert np.allclose(out_full[0], out_single[0], atol=1e-5)
    assert np.allclose(out_full.mean(axis=2), 0.0, atol=1e-4)
    assert np.allclose(out_full.std(axis=2), 1.0, atol=1e-2)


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
