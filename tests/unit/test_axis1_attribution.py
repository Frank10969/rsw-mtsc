from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes.axis1_preprocessing import run_attribution
from axes.axis1_preprocessing.core import attribution, normalization
from axes.axis1_preprocessing.core.pipelines import NORM_LEVELS
from lib.columns import CHANNEL_COLUMNS
from lib.constants import PHASE_BOUNDARIES
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE, SPLIT_TRAIN_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE, save_subsample_npz
from lib.xai import load_attributions
from tests.unit.axis1_fakes import CLASS_NAMES, make_split, small_estimator


def test_compute_norm_quartiles_and_separation_ratio_over_main_only() -> None:
    n_classes = len(CLASS_NAMES)
    per_class = 5
    n_cases = n_classes * per_class
    offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    X = np.zeros((n_cases, 3, 800), dtype=np.float32)
    y = np.repeat(np.arange(n_classes, dtype=np.int64), per_class)
    point = np.array([f"P{i % per_class}" for i in range(n_cases)])

    start, end = PHASE_BOUNDARIES["MAIN"]
    for cls_idx in range(n_classes):
        rows = slice(cls_idx * per_class, (cls_idx + 1) * per_class)
        X[rows, 1, start:end] = cls_idx * 10.0 + offsets[:, None]
        X[rows, 1, :start] = cls_idx * 100.0
        X[rows, 1, end:] = -cls_idx * 100.0

    quartiles = normalization.compute_norm_quartiles(X, y, point, CLASS_NAMES, channels=("force",))
    ratios = normalization.separation_ratio(quartiles)

    assert set(quartiles["norm"]) == set(NORM_LEVELS)
    assert set(quartiles["channel"]) == {"force"}
    assert list(ratios.columns) == list(NORM_LEVELS)
    assert ratios.loc["force", "none"] == pytest.approx(15.0)
    assert ratios.loc["force", "global_z"] == pytest.approx(15.0, rel=1e-5)
    assert ratios.loc["force", "instance_z"] < ratios.loc["force", "none"]


def test_run_xai_analysis_fits_seed42_models_directly_and_writes_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    split_dir = frozen_split_dir()
    split_dir.mkdir(parents=True)
    rng = np.random.default_rng(11)

    X_train, y_train, point_train = make_split(32, rng)
    X_test, y_test, point_test = make_split(24, rng)
    np.savez_compressed(split_dir / SPLIT_TRAIN_FILE, X=X_train, y=y_train, point=point_train, indices=np.arange(32))
    np.savez_compressed(split_dir / SPLIT_TEST_FILE, X=X_test, y=y_test, point=point_test, indices=np.arange(24))
    (split_dir / SPLIT_META_FILE).write_text(json.dumps({"classes_raw": CLASS_NAMES}), encoding="utf-8")

    run_dir = tmp_path / "run"
    save_subsample_npz(X_train, y_train, point_train, np.arange(32), run_dir / SUBSAMPLE_FILE)
    out_dir = tmp_path / "xai"
    seen_seeds: list[int] = []

    def tracking_estimator(seed: int) -> object:
        seen_seeds.append(seed)
        return small_estimator(seed)

    monkeypatch.setattr(run_attribution, "configure_root", lambda **kwargs: None)
    monkeypatch.setattr(attribution, "default_estimator", tracking_estimator)
    run_attribution.main(
        ["--run-dir", str(run_dir), "--out-dir", str(out_dir), "--n-perturbations", "30", "--max-per-class", "3"]
    )

    assert seen_seeds == [42, 42]
    assert not list(run_dir.rglob("*.joblib"))
    assert not list(out_dir.rglob("*.joblib"))

    pad_occ = load_attributions(out_dir / "attribution_pad_global_z_occlusion.npz")
    main_occ = load_attributions(out_dir / "attribution_main_global_z_occlusion.npz")
    pad_lime = load_attributions(out_dir / "attribution_pad_global_z_lime.npz")
    main_lime = load_attributions(out_dir / "attribution_main_global_z_lime.npz")

    assert pad_occ["attribution"].shape[1:] == (3, 32)
    assert main_occ["attribution"].shape[1:] == (3, 22)
    assert pad_lime["attribution"].shape[1:] == (3, 32)
    assert main_lime["attribution"].shape[1:] == (3, 22)
    assert (out_dir / attribution.PHASE_SHARES_FILE).exists()
    assert (out_dir / attribution.QUARTILES_FILE).exists()
    assert (out_dir / attribution.SEPARATION_FILE).exists()
    assert (out_dir / attribution.BURNT_SPOT_CURVES_FILE).exists()
    assert tuple(CHANNEL_COLUMNS) == normalization.DEFAULT_CHANNELS
    quartiles = pd.read_csv(out_dir / attribution.QUARTILES_FILE)
    ratios = pd.read_csv(out_dir / attribution.SEPARATION_FILE, index_col=0)
    assert set(quartiles["channel"]) == set(CHANNEL_COLUMNS)
    assert set(ratios.index) == set(CHANNEL_COLUMNS)
