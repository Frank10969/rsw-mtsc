from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.cell_layout import load_train_meta_rows
from axes.axis2_architecture_scaling.core.tabpfn_cell import (
    TabPFNCellEstimator,
    build_train_features,
    catch22_test_cache_path,
    catch22_train_cache_path,
    category_levels,
    get_or_extract_catch22,
    to_tabpfn_numeric,
)

pytestmark = pytest.mark.usefixtures("empty_exclusions")


CHANNELS = 3


SERIES_LENGTH = 8


SEED = 42


def stub_catch22(n_calls: list[int]):

    def extractor(X, channel_names, progress_desc="Catch22"):
        n_calls[0] += 1
        n = len(np.asarray(X))
        names = [f"{ch}_feat{i}" for ch in channel_names for i in range(2)]
        features = np.arange(n * len(names), dtype=float).reshape(n, len(names))
        return features, names

    return extractor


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


class StubInner:
    def __init__(self) -> None:
        self.fit_X = None
        self.fit_y = None
        self.predict_calls: list[pd.DataFrame] = []

    def fit(self, X, y):
        self.fit_X = X
        self.fit_y = y
        return self

    def predict(self, X):
        self.predict_calls.append(X)
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        self.predict_calls.append(X)
        return np.full((len(X), 2), 0.5)


def test_catch22_cache_hit_second_call_does_not_reextract(tmp_path):
    cache_path = tmp_path / "features" / "catch22_n5.npz"
    calls = [0]
    extractor = stub_catch22(calls)
    X = np.zeros((5, CHANNELS, SERIES_LENGTH))

    features_1, names_1 = get_or_extract_catch22(X, cache_path, ["a", "b", "c"], extractor=extractor)
    assert calls[0] == 1
    assert cache_path.exists()

    features_2, names_2 = get_or_extract_catch22(X, cache_path, ["a", "b", "c"], extractor=extractor)
    assert calls[0] == 1
    np.testing.assert_array_equal(features_1, features_2)
    assert names_1 == names_2


def test_catch22_cache_paths_are_per_size_and_one_test_file(tmp_path):
    p10k = catch22_train_cache_path(tmp_path, 10_000)
    p1000 = catch22_train_cache_path(tmp_path, 1_000)
    p_test = catch22_test_cache_path(tmp_path)
    assert p10k != p1000
    assert p10k.name == "catch22_n10000.npz"
    assert p_test.name == "catch22_test.npz"
    assert p10k.parent == p_test.parent == tmp_path / "features"


def test_train_meta_alignment_selects_exact_local_indices_rows(tmp_path):
    split_dir = tmp_path / "split"
    write_train_meta(split_dir, n_rows=6)
    local_indices = np.array([4, 0, 2])

    rows = load_train_meta_rows(split_dir, local_indices)

    assert list(rows["row_id"]) == ["row4", "row0", "row2"]
    assert list(rows["point"]) == ["p4", "p0", "p2"]


def test_wrapper_fit_predict_end_to_end_with_stubbed_inner(tmp_path):
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    n_train_source = 5
    train_size = 3
    n_test = 4
    write_train_meta(split_dir, n_rows=n_train_source)
    write_test_meta(split_dir, n_rows=n_test)

    context = CellContext(
        train_size=train_size,
        seed=SEED,
        data_dir=data_dir,
        split_dir=split_dir,
        local_indices=np.array([1, 3, 0]),
    )
    calls = [0]
    extractor = stub_catch22(calls)
    inner = StubInner()
    wrapper = TabPFNCellEstimator(inner, context, extractor=extractor)

    X_train = np.zeros((train_size, CHANNELS, SERIES_LENGTH))
    y_train = np.array([0, 1, 0])
    wrapper.fit(X_train, y_train)
    assert calls[0] == 1
    assert inner.fit_X.shape[0] == train_size
    np.testing.assert_array_equal(inner.fit_y, y_train)
    assert wrapper.n_features_in_ == wrapper.fit_features.shape[1]
    assert list(wrapper.feature_names_in_) == list(wrapper.fit_features.columns)

    y_pred_train = wrapper.predict(X_train)
    assert calls[0] == 1
    assert len(y_pred_train) == train_size

    X_test = np.zeros((n_test, CHANNELS, SERIES_LENGTH))
    proba_test = wrapper.predict_proba(X_test)
    assert calls[0] == 2
    assert proba_test.shape == (n_test, 2)
    assert catch22_train_cache_path(data_dir, train_size).exists()
    assert catch22_test_cache_path(data_dir).exists()

    wrapper2 = TabPFNCellEstimator(StubInner(), context, extractor=extractor)
    wrapper2.fit(X_train, y_train)
    assert calls[0] == 2


def test_persist_icl_context_writes_features_and_labels(tmp_path):
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    write_train_meta(split_dir, n_rows=3)
    write_test_meta(split_dir, n_rows=2)
    context = CellContext(
        train_size=3, seed=SEED, data_dir=data_dir, split_dir=split_dir, local_indices=np.array([0, 1, 2])
    )
    calls = [0]
    wrapper = TabPFNCellEstimator(StubInner(), context, extractor=stub_catch22(calls))
    X_train = np.zeros((3, CHANNELS, SERIES_LENGTH))
    y_train = np.array([0, 1, 1])
    wrapper.fit(X_train, y_train)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    artifact_name = wrapper.persist_cell_model(out_dir)

    with np.load(out_dir / artifact_name, allow_pickle=True) as artifact:
        assert artifact["X"].shape[0] == 3
        np.testing.assert_array_equal(artifact["y"], y_train)


def test_build_train_features_combines_catch22_and_metadata_columns(tmp_path):
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    write_train_meta(split_dir, n_rows=3)
    context = CellContext(
        train_size=3, seed=SEED, data_dir=data_dir, split_dir=split_dir, local_indices=np.array([0, 1, 2])
    )
    calls = [0]
    X_train = np.zeros((3, CHANNELS, SERIES_LENGTH))
    features = build_train_features(X_train, context, extractor=stub_catch22(calls))
    assert len(features) == 3
    assert any(column.endswith("_feat0") for column in features.columns)


def test_to_tabpfn_numeric_makes_frame_float_castable_with_stable_codes():
    train = pd.DataFrame(
        {
            "c22_0": [1.0, 2.0, 3.0],
            "point": pd.Categorical(["a", "b", "a"]),
            "count": pd.array([1, pd.NA, 3], dtype="Int32"),
        }
    )
    levels = category_levels(train)
    train_num = to_tabpfn_numeric(train, levels)
    np.asarray(train_num, dtype=float)
    assert train_num["point"].tolist() == [0.0, 1.0, 0.0]
    assert np.isnan(train_num["count"].iloc[1])

    test = pd.DataFrame(
        {
            "c22_0": [4.0],
            "point": pd.Categorical(["unseen"]),
            "count": pd.array([pd.NA], dtype="Int32"),
        }
    )
    test_num = to_tabpfn_numeric(test, levels)
    np.asarray(test_num, dtype=float)
    assert np.isnan(test_num["point"].iloc[0])
    assert np.isnan(test_num["count"].iloc[0])


def test_in_context_line_uses_the_caching_fit_mode(monkeypatch):
    from axes.axis2_architecture_scaling.core import tabpfn_cell

    captured: dict = {}

    class RecordingInner:
        def set_params(self, **params):
            captured.update(params)
            return self

    monkeypatch.setattr(
        "models.tabpfn.models.build_tabpfn_classifier", lambda **kwargs: RecordingInner(), raising=False
    )
    tabpfn_cell.build_tabpfn_icl(SEED, 1_000_000, context=None)

    assert captured["fit_mode"] == "fit_with_cache"
    assert captured["ignore_pretraining_limits"] is True
