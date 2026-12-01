from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.cell import MODEL_BUILDERS, run_cell
from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.cell_layout import MANIFEST_FILE, METRICS_FILE, MODEL_FILE, PROBAS_FILE
from axes.axis2_architecture_scaling.core.hybrid_cell import XGB_META_TUNED_PARAMS
from axes.axis2_architecture_scaling.core.model_groups import AXIS2_MODELS, POSTHOC_EXCLUDED_MODELS
from axes.axis2_architecture_scaling.core.tabpfn_cell import TabPFNCellEstimator
from axes.axis2_architecture_scaling.core.xgboost_cell import (
    XGBOOST_MODELS,
    XGBoostCellClassifier,
    build_xgboost_cell,
)
from lib.splits.axis2.subsample_creation import axis2_subsample_dir, size_dir
from lib.splits.axis2.val_creation import create_axis2_val
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE, SPLIT_TEST_META_FILE, SPLIT_TRAIN_META_FILE
from lib.splits.subsample import save_subsample_npz

pytestmark = pytest.mark.usefixtures("empty_exclusions")

CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
N_CLASSES = len(CLASSES_RAW)
N_TRAIN = 8
N_TEST = 12
VAL_SOURCE_ROWS = 200
CHANNELS = 3
SERIES_LENGTH = 8
SEED = 42


class StubTabPFNInner:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.full((len(X), N_CLASSES), 1.0 / N_CLASSES)


def stub_catch22(X, channel_names, progress_desc="Catch22"):
    n = len(np.asarray(X))
    names = [f"{ch}_feat{i}" for ch in channel_names for i in range(2)]
    features = np.arange(n * len(names), dtype=float).reshape(n, len(names))
    return features, names


def make_context(tmp_path: Path) -> CellContext:
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    split_dir.mkdir(parents=True, exist_ok=True)
    y_train = np.arange(N_TRAIN) % N_CLASSES
    X_train = np.zeros((N_TRAIN, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    point_train = np.array([f"p{i}" for i in range(N_TRAIN)])
    save_subsample_npz(
        X_train,
        y_train,
        point_train,
        np.arange(N_TRAIN),
        size_dir(axis2_subsample_dir(data_dir), N_TRAIN) / "subsample.npz",
    )
    y_test = np.arange(N_TEST) % N_CLASSES
    X_test = np.zeros((N_TEST, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    np.savez(split_dir / SPLIT_TEST_FILE, X=X_test, y=y_test, point=np.array([f"t{i}" for i in range(N_TEST)]))
    (split_dir / SPLIT_META_FILE).write_text(
        json.dumps({"dataset_name": "synthetic", "classes_raw": CLASSES_RAW}), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "defect_group": ["OK"] * VAL_SOURCE_ROWS,
            "row_id": [f"row{i}" for i in range(VAL_SOURCE_ROWS)],
            "point": [f"p{i % 3}" for i in range(VAL_SOURCE_ROWS)],
        }
    ).to_parquet(split_dir / SPLIT_TRAIN_META_FILE)
    pd.DataFrame(
        {
            "defect_group": ["OK"] * N_TEST,
            "row_id": [f"trow{i}" for i in range(N_TEST)],
            "point": [f"tp{i % 3}" for i in range(N_TEST)],
        }
    ).to_parquet(split_dir / SPLIT_TEST_META_FILE)

    y_val = np.concatenate([np.full(50, label) for label in range(N_CLASSES)])
    X_val = np.zeros((len(y_val), CHANNELS, SERIES_LENGTH), dtype=np.float32)
    val_meta = {
        "dataset_name": "synthetic",
        "classes_raw": CLASSES_RAW,
        "priors_global": {str(label): 1.0 / N_CLASSES for label in range(N_CLASSES)},
        "n_samples": len(y_val),
    }
    create_axis2_val(
        X_val,
        y_val,
        np.array([f"v{i}" for i in range(len(y_val))]),
        val_meta,
        data_dir,
        val_size=40,
        seed=SEED,
        exclude_size=0,
    )
    return CellContext(
        train_size=N_TRAIN,
        seed=SEED,
        data_dir=data_dir,
        split_dir=split_dir,
        local_indices=np.arange(N_TRAIN),
    )


def test_feature_matrix_matches_tabpfn_cell_columns(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    X = np.zeros((N_TRAIN, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    y = np.arange(N_TRAIN) % N_CLASSES

    tabpfn = TabPFNCellEstimator(StubTabPFNInner(), context, extractor=stub_catch22).fit(X, y)
    xgb = build_xgboost_cell(SEED, context, balanced=False, extractor=stub_catch22).fit(X, y)

    assert xgb.n_features_in_ == tabpfn.n_features_in_
    assert list(xgb.feature_names_in_) == list(tabpfn.feature_names_in_)


def test_balanced_weights_lift_minority_probability() -> None:
    features = np.zeros((100, 2))
    y = np.array([0] * 90 + [1] * 10)

    plain = XGBoostCellClassifier(SEED, balanced=False).fit(features, y).predict_proba(features[:1])[0, 1]
    balanced = XGBoostCellClassifier(SEED, balanced=True).fit(features, y).predict_proba(features[:1])[0, 1]

    assert plain < 0.2
    assert balanced > 0.4


def test_default_hyperparameters_have_no_tuned_overrides() -> None:
    features = np.zeros((20, 2))
    y = np.array([0] * 10 + [1] * 10)

    fitted = XGBoostCellClassifier(SEED, balanced=False).fit(features, y).model_
    config = json.loads(fitted.get_booster().save_config())
    tree_params = config["learner"]["gradient_booster"]["tree_train_param"]

    assert tree_params["max_depth"] == "6"
    assert float(tree_params["learning_rate"]) == pytest.approx(0.3)
    assert fitted.get_params()["max_depth"] != XGB_META_TUNED_PARAMS["max_depth"]


def test_columns_follow_classes_when_middle_class_missing() -> None:
    features = np.arange(20, dtype=float).reshape(10, 2)
    y = np.array([0, 3] * 5)

    model = XGBoostCellClassifier(SEED, balanced=False).fit(features, y)

    assert list(model.classes_) == [0, 3]
    assert model.predict_proba(features).shape == (10, 2)
    assert set(model.predict(features)) <= {0, 3}


def test_xgboost_models_registered_outside_reference_run() -> None:
    assert XGBOOST_MODELS == ("xgboost_unweighted", "xgboost_balanced")
    for name in XGBOOST_MODELS:
        assert name in MODEL_BUILDERS
        assert name in POSTHOC_EXCLUDED_MODELS
        assert name not in AXIS2_MODELS
    assert "xgboost_tuned_unweighted" not in MODEL_BUILDERS
    assert "xgboost_tuned_balanced" not in MODEL_BUILDERS


def test_xgboost_cell_roundtrip_writes_contract_without_posthoc(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    context = make_context(tmp_path)
    out_dir = tmp_path / "cells" / f"n{N_TRAIN}" / "xgboost_balanced"

    def factory(model, seed, train_size, context):
        return build_xgboost_cell(seed, context, balanced=model == "xgboost_balanced", extractor=stub_catch22)

    run_cell(
        "xgboost_balanced",
        N_TRAIN,
        out_dir,
        data_dir=context.data_dir,
        split_dir=context.split_dir,
        seed=SEED,
        estimator_factory=factory,
    )

    for artifact in (METRICS_FILE, PROBAS_FILE, MODEL_FILE, MANIFEST_FILE):
        assert (out_dir / artifact).is_file(), artifact
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["model"] == "xgboost_balanced"
    assert manifest["n_features_in"] == len(manifest["feature_names"]) > 0
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert not any(key.startswith("posthoc_") for key in metrics)
    with np.load(out_dir / PROBAS_FILE) as probas:
        assert probas["y_proba_test"].shape == (N_TEST, N_CLASSES)
        assert "y_proba_val" not in probas.files
