from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.hybrid_cell import (
    HYBRID_VOTING_CONFIG_FILE,
    XGB_META_TUNED_PARAMS,
    BalancedSampleWeightEstimator,
    HybridCellEstimator,
    build_hybrid,
    build_train_view,
    build_view,
    channels_to_dataframe,
)
from axes.axis2_architecture_scaling.run_axis2 import LAUNCH_SPECS, NATIVE_SPEC
from lib.estimators import BaseTSCEstimator
from models.hybrid_ensemble.estimator import HybridEnsembleEstimator

pytestmark = pytest.mark.usefixtures("empty_exclusions")

CHANNELS = 3
SERIES_LENGTH = 5
SEED = 42


class ConstantStub(BaseTSCEstimator):
    def __init__(self, constant: int = 0):
        self.constant = constant

    def fit_model(self, X, y, sample_weight):
        pass

    def predict(self, X):
        return np.full(len(np.asarray(X)), self.constant, dtype=np.int64)

    def predict_proba(self, X):
        n = len(np.asarray(X))
        proba = np.zeros((n, self.n_classes_))
        col = int(np.where(self.classes_ == self.constant)[0][0]) if self.constant in self.classes_ else 0
        proba[:, col] = 1.0
        return proba


def write_train_meta(split_dir, n_rows: int) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "defect_group": ["OK"] * n_rows,
            "row_id": [f"row{i}" for i in range(n_rows)],
            "point": [f"p{i}" for i in range(n_rows)],
        }
    )
    df.to_parquet(split_dir / "train_meta.parquet")


def write_test_meta(split_dir, n_rows: int) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "defect_group": ["OK"] * n_rows,
            "row_id": [f"trow{i}" for i in range(n_rows)],
            "point": [f"tp{i}" for i in range(n_rows)],
        }
    )
    df.to_parquet(split_dir / "test_meta.parquet")


def make_curve_tensor(n: int) -> np.ndarray:
    X = np.zeros((n, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    for i in range(n):
        for ch in range(CHANNELS):
            X[i, ch, :] = i * 100 + ch
    return X


def test_channels_to_dataframe_has_named_array_columns():
    X = make_curve_tensor(3)
    df = channels_to_dataframe(X)
    assert list(df.columns) == ["displacement", "force", "resistance"]
    for ch, col in enumerate(df.columns):
        for i in range(3):
            np.testing.assert_array_equal(df[col].iloc[i], X[i, ch, :])


def test_build_view_row_aligns_cases_and_metadata():
    X = make_curve_tensor(3)
    meta_rows = pd.DataFrame({"row_id": ["a", "b", "c"], "point": ["p1", "p2", "p3"]})
    df = build_view(X, meta_rows)
    assert list(df["row_id"]) == ["a", "b", "c"]
    np.testing.assert_array_equal(df["displacement"].iloc[1], X[1, 0, :])


def test_build_view_rejects_row_count_mismatch():
    X = make_curve_tensor(3)
    meta_rows = pd.DataFrame({"row_id": ["a", "b"]})
    with pytest.raises(ValueError, match="row mismatch: cases 3, metadata 2"):
        build_view(X, meta_rows)


def test_build_train_view_selects_exact_local_indices_rows_aligned_to_cases(tmp_path):
    split_dir = tmp_path / "split"
    write_train_meta(split_dir, n_rows=6)
    local_indices = np.array([4, 0, 2])
    X = make_curve_tensor(len(local_indices))
    context = CellContext(
        train_size=3, seed=SEED, data_dir=tmp_path / "data", split_dir=split_dir, local_indices=local_indices
    )

    view = build_train_view(X, context)

    assert list(view["row_id"]) == ["row4", "row0", "row2"]
    assert list(view["point"]) == ["p4", "p0", "p2"]
    for ch, col in enumerate(["displacement", "force", "resistance"]):
        np.testing.assert_array_equal(view[col].iloc[0], X[0, ch, :])
        np.testing.assert_array_equal(view[col].iloc[2], X[2, ch, :])


def test_build_train_view_missing_train_meta_raises_clear_error(tmp_path):
    split_dir = tmp_path / "split"
    context = CellContext(
        train_size=3, seed=SEED, data_dir=tmp_path / "data", split_dir=split_dir, local_indices=np.array([0, 1, 2])
    )
    with pytest.raises(FileNotFoundError):
        build_train_view(make_curve_tensor(3), context)


def test_build_hybrid_uses_gpu_quant_at_every_size(tmp_path):
    context = CellContext(
        train_size=1_000,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=tmp_path / "split",
        local_indices=np.array([0]),
    )
    for train_size in (1_000, 100_000):
        wrapper = build_hybrid(SEED, train_size, context)
        assert isinstance(wrapper, HybridCellEstimator)
        base_learners = dict(wrapper.inner.base_learners)
        assert list(base_learners) == ["hydra", "quant", "xgboost_meta"]
        assert base_learners["quant"].inner.use_gpu is True
        assert base_learners["hydra"].channel_columns == ["displacement", "force", "resistance"]
        assert base_learners["quant"].channel_columns == ["displacement", "force", "resistance"]


def test_build_hybrid_sets_balanced_class_weight_on_channel_base_learners(tmp_path):
    context = CellContext(
        train_size=1_000,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=tmp_path / "split",
        local_indices=np.array([0]),
    )
    base_learners = dict(build_hybrid(SEED, 1_000, context).inner.base_learners)
    assert base_learners["hydra"].inner.class_weight == "balanced"
    assert base_learners["quant"].inner.class_weight == "balanced"


def test_build_hybrid_wraps_meta_with_balanced_sample_weight(tmp_path):
    context = CellContext(
        train_size=1_000,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=tmp_path / "split",
        local_indices=np.array([0]),
    )
    base_learners = dict(build_hybrid(SEED, 1_000, context).inner.base_learners)
    assert isinstance(base_learners["xgboost_meta"].inner, BalancedSampleWeightEstimator)


def test_build_hybrid_sets_tuned_xgb_params_on_meta_base_learner(tmp_path):
    context = CellContext(
        train_size=1_000,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=tmp_path / "split",
        local_indices=np.array([0]),
    )
    base_learners = dict(build_hybrid(SEED, 1_000, context).inner.base_learners)
    meta_estimator = base_learners["xgboost_meta"].inner.inner
    assert meta_estimator.xgb_params == XGB_META_TUNED_PARAMS


def test_balanced_sample_weight_estimator_feeds_balanced_weights_to_inner():
    from sklearn.utils.class_weight import compute_sample_weight

    captured: dict = {}

    class CaptureStub(BaseTSCEstimator):
        @property
        def supports_sample_weight(self) -> bool:
            return True

        def fit_model(self, X, y, sample_weight):
            captured["sw"] = sample_weight

        def predict_proba(self, X):
            n = len(np.asarray(X))
            return np.tile([1.0, 0.0], (n, 1))

    y = np.array([0, 0, 0, 1])
    wrapped = BalancedSampleWeightEstimator(CaptureStub())
    wrapped.fit(np.zeros((4, 2)), y)
    np.testing.assert_allclose(captured["sw"], compute_sample_weight("balanced", y))
    assert np.array_equal(wrapped.predict(np.zeros((2, 2))), np.array([0, 0]))


def test_wrapper_fit_predict_end_to_end_preserves_hard_voting(tmp_path):
    split_dir = tmp_path / "split"
    n_train = 6
    n_test = 4
    write_train_meta(split_dir, n_rows=n_train)
    write_test_meta(split_dir, n_rows=n_test)
    context = CellContext(
        train_size=n_train,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=split_dir,
        local_indices=np.arange(n_train),
    )

    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(1)), ("xgboost_meta", ConstantStub(2))]
    inner = HybridEnsembleEstimator(base_learners=base_learners)
    wrapper = HybridCellEstimator(inner, context)

    X_train = make_curve_tensor(n_train)
    y_train = np.array([0, 1, 2, 0, 1, 2])
    wrapper.fit(X_train, y_train)
    assert inner.tie_break_index_ == 1

    y_pred_train = wrapper.predict(X_train)
    assert np.all(y_pred_train == 1)

    X_test = make_curve_tensor(n_test)
    proba_test = wrapper.predict_proba(X_test)
    assert proba_test.shape == (n_test, 3)
    assert np.allclose(proba_test.sum(axis=1), 1.0)
    assert np.all(wrapper.predict(X_test) == 1)


def test_wrapper_majority_vote_no_tie(tmp_path):
    split_dir = tmp_path / "split"
    n_train = 4
    write_train_meta(split_dir, n_rows=n_train)
    context = CellContext(
        train_size=n_train,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=split_dir,
        local_indices=np.arange(n_train),
    )
    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(0)), ("xgboost_meta", ConstantStub(1))]
    inner = HybridEnsembleEstimator(base_learners=base_learners)
    wrapper = HybridCellEstimator(inner, context)

    X_train = make_curve_tensor(n_train)
    wrapper.fit(X_train, np.array([0, 1, 0, 1]))
    assert np.all(wrapper.predict(X_train) == 0)


def test_persist_cell_model_writes_three_base_learners_and_voting_config(tmp_path):
    split_dir = tmp_path / "split"
    n_train = 3
    write_train_meta(split_dir, n_rows=n_train)
    context = CellContext(
        train_size=n_train,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=split_dir,
        local_indices=np.arange(n_train),
    )
    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(1)), ("xgboost_meta", ConstantStub(2))]
    inner = HybridEnsembleEstimator(base_learners=base_learners)
    wrapper = HybridCellEstimator(inner, context)
    wrapper.fit(make_curve_tensor(n_train), np.array([0, 1, 2]))

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    artifacts = wrapper.persist_cell_model(out_dir)

    assert artifacts == [
        "hybrid_base_learner_hydra.joblib",
        "hybrid_base_learner_quant.joblib",
        "hybrid_base_learner_xgboost_meta.joblib",
        HYBRID_VOTING_CONFIG_FILE,
    ]
    for name in artifacts:
        assert (out_dir / name).exists()

    config = json.loads((out_dir / HYBRID_VOTING_CONFIG_FILE).read_text(encoding="utf-8"))
    assert config["base_learner_names"] == ["hydra", "quant", "xgboost_meta"]
    assert config["tie_break_name"] == "quant"
    assert config["tie_break_index"] == 1


def test_persist_cell_model_requires_fitted_estimator(tmp_path):
    context = CellContext(
        train_size=3,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=tmp_path / "split",
        local_indices=np.arange(3),
    )
    inner = HybridEnsembleEstimator(base_learners=[("a", ConstantStub(0))])
    wrapper = HybridCellEstimator(inner, context)
    with pytest.raises(RuntimeError, match="not fitted"):
        wrapper.persist_cell_model(tmp_path / "out")


def test_launch_specs_registers_hybrid_as_native():
    assert LAUNCH_SPECS["hybrid"] is NATIVE_SPEC


def test_wrapper_chunked_test_predict_matches_single_chunk(tmp_path, monkeypatch):
    from axes.axis2_architecture_scaling.core import hybrid_cell as hybrid_cell_module

    split_dir = tmp_path / "split"
    n_train, n_test = 4, 5
    write_train_meta(split_dir, n_rows=n_train)
    write_test_meta(split_dir, n_rows=n_test)
    context = CellContext(
        train_size=n_train,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=split_dir,
        local_indices=np.arange(n_train),
    )
    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(1)), ("xgboost_meta", ConstantStub(1))]
    inner = HybridEnsembleEstimator(base_learners=base_learners)
    wrapper = HybridCellEstimator(inner, context)
    wrapper.fit(make_curve_tensor(n_train), np.array([0, 1, 2, 1]))

    X_test = make_curve_tensor(n_test)
    pred_single = wrapper.predict(X_test)
    proba_single = wrapper.predict_proba(X_test)

    monkeypatch.setattr(hybrid_cell_module, "HYBRID_PREDICT_CHUNK_ROWS", 2)
    assert np.array_equal(wrapper.predict(X_test), pred_single)
    assert np.allclose(wrapper.predict_proba(X_test), proba_single)
    assert len(pred_single) == n_test


def test_view_chunks_rejects_row_count_mismatch_against_test_metadata(tmp_path, monkeypatch):
    from axes.axis2_architecture_scaling.core import hybrid_cell as hybrid_cell_module

    split_dir = tmp_path / "split"
    n_train, n_test = 4, 6
    write_train_meta(split_dir, n_rows=n_train)
    write_test_meta(split_dir, n_rows=n_test)
    context = CellContext(
        train_size=n_train,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=split_dir,
        local_indices=np.arange(n_train),
    )
    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(1)), ("xgboost_meta", ConstantStub(1))]
    wrapper = HybridCellEstimator(HybridEnsembleEstimator(base_learners=base_learners), context)
    wrapper.fit(make_curve_tensor(n_train), np.array([0, 1, 2, 1]))
    monkeypatch.setattr(hybrid_cell_module, "HYBRID_PREDICT_CHUNK_ROWS", 2)

    with pytest.raises(ValueError, match="row mismatch: cases 4, test metadata 6"):
        wrapper.predict(make_curve_tensor(4))


def test_hybrid_quant_base_learner_uses_the_same_pasting_batch_as_the_standalone_cell():
    from axes.axis2_architecture_scaling.core.hybrid_cell import build_hybrid_base_learners
    from models.quant.pasting import DEFAULT_PASTING_BATCH_ROWS

    base_learners = dict(build_hybrid_base_learners(seed=42))
    assert base_learners["quant"].inner.pasting_batch_rows == DEFAULT_PASTING_BATCH_ROWS


def test_cell_extra_arrays_exposes_per_base_learner_test_predictions(tmp_path):
    split_dir = tmp_path / "split"
    n_train, n_test = 6, 4
    write_train_meta(split_dir, n_rows=n_train)
    write_test_meta(split_dir, n_rows=n_test)
    context = CellContext(
        train_size=n_train,
        seed=SEED,
        data_dir=tmp_path / "data",
        split_dir=split_dir,
        local_indices=np.arange(n_train),
    )
    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(1)), ("xgboost_meta", ConstantStub(2))]
    wrapper = HybridCellEstimator(HybridEnsembleEstimator(base_learners=base_learners), context)
    wrapper.fit(make_curve_tensor(n_train), np.array([0, 1, 2, 0, 1, 2]))

    arrays = wrapper.cell_extra_arrays(make_curve_tensor(n_test))

    assert set(arrays) == {"base_learner_pred_hydra", "base_learner_pred_quant", "base_learner_pred_xgboost_meta"}
    assert np.all(arrays["base_learner_pred_hydra"] == 0)
    assert np.all(arrays["base_learner_pred_quant"] == 1)
    assert np.all(arrays["base_learner_pred_xgboost_meta"] == 2)
    assert all(a.shape == (n_test,) for a in arrays.values())


def test_cell_extra_arrays_needs_a_fitted_ensemble(tmp_path):
    split_dir = tmp_path / "split"
    write_test_meta(split_dir, n_rows=4)
    context = CellContext(
        train_size=4, seed=SEED, data_dir=tmp_path / "data", split_dir=split_dir, local_indices=np.arange(4)
    )
    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(1)), ("xgboost_meta", ConstantStub(2))]
    wrapper = HybridCellEstimator(HybridEnsembleEstimator(base_learners=base_learners), context)
    assert wrapper.cell_extra_arrays(make_curve_tensor(4)) == {}


def test_wrapper_scores_the_validation_set_through_its_own_indices(tmp_path):
    split_dir = tmp_path / "split"
    write_train_meta(split_dir, n_rows=6)
    write_test_meta(split_dir, n_rows=2)
    context = CellContext(
        train_size=6, seed=SEED, data_dir=tmp_path / "data", split_dir=split_dir, local_indices=np.arange(6)
    )
    base_learners = [("hydra", ConstantStub(0)), ("quant", ConstantStub(1)), ("xgboost_meta", ConstantStub(2))]
    wrapper = HybridCellEstimator(HybridEnsembleEstimator(base_learners=base_learners), context)
    wrapper.fit(make_curve_tensor(6), np.array([0, 1, 2, 0, 1, 2]))

    proba = wrapper.predict_proba_val(make_curve_tensor(2), np.array([0, 3]))

    assert proba.shape == (2, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_known_tensor_reuse_yields_the_same_tensor_as_the_rebuild():
    import numpy as np

    from axes.axis2_architecture_scaling.core.hybrid_cell import channels_to_dataframe
    from lib.columns import CHANNEL_COLUMNS
    from lib.tensors import convert_to_3d_array
    from models.hybrid_ensemble.routing import ChannelViewEstimator, KnownTensorViews

    X = np.random.default_rng(0).normal(size=(12, 3, 32)).astype(np.float32)
    view = channels_to_dataframe(X)
    known = KnownTensorViews()
    known.register(view, X)

    router = ChannelViewEstimator(inner=None, channel_columns=CHANNEL_COLUMNS, known_tensors=known)
    router.channel_columns_ = CHANNEL_COLUMNS
    assert np.array_equal(router.as_tensor(view), convert_to_3d_array(view, CHANNEL_COLUMNS))
    assert router.as_tensor(view) is X

    other = channels_to_dataframe(X[:4])
    assert router.as_tensor(other) is not X
    assert np.array_equal(router.as_tensor(other), X[:4])


def test_known_tensor_reuse_is_skipped_when_a_normalisation_is_configured():
    import numpy as np

    from axes.axis2_architecture_scaling.core.hybrid_cell import channels_to_dataframe
    from lib.columns import CHANNEL_COLUMNS
    from models.hybrid_ensemble.routing import ChannelViewEstimator, KnownTensorViews

    X = np.random.default_rng(1).normal(size=(8, 3, 16)).astype(np.float32)
    view = channels_to_dataframe(X)
    known = KnownTensorViews()
    known.register(view, X)

    router = ChannelViewEstimator(
        inner=None, channel_columns=CHANNEL_COLUMNS, norm_type="global_z", known_tensors=known
    )
    router.channel_columns_ = CHANNEL_COLUMNS
    assert router.as_tensor(view) is not X
