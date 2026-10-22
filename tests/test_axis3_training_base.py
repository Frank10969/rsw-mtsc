from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("resource")

from axes.axis2_architecture_scaling.core.cell_layout import MANIFEST_FILE, METRICS_FILE
from axes.axis2_architecture_scaling.core.tabpfn_cell import TABPFN_ICL_ARTIFACT_FILE
from axes.axis3_heterogeneity.core import base_features as feat
from axes.axis3_heterogeneity.core import baseline_arm, training_base, training_base_io
from axes.axis3_heterogeneity.core.artifact_layout import PREDICTIONS_FILE, PREDICTIONS_TRAIN_FILE
from axis3_fakes import FakeTrainableClassifier
from lib.columns import CHANNEL_COLUMNS
from lib.constants import RANDOM_STATE, SAMPLE_ID_COLUMN
from lib.feature_extraction import get_catch22_feature_names
from lib.splits.axis3 import (
    CRITICAL_ERROR_LABEL,
    DEFECT_GROUP_COL,
    FOUR_CLASSES,
    GLOBAL_CUT,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    MATERIAL_GROUPS,
    TEST_LABEL,
    THICKNESS_LABELS,
    TRAIN_LABEL,
)

N_CATCH22_COLUMNS = 66
N_META_COLUMNS = 3
SEED = 42
FULL_CONTEXT = training_base.LoadContext(GLOBAL_CUT, SEED, -1, feat.FEATURE_SPACE_FULL)
POINT_ESTIMATOR = "baseline_point"


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def meta_columns() -> list[str]:
    return [f"meta_{i}" for i in range(N_META_COLUMNS)]


@pytest.fixture
def feature_frame(meta_columns: list[str]) -> pd.DataFrame:
    columns = [f"c22_{i}" for i in range(N_CATCH22_COLUMNS)] + meta_columns
    return pd.DataFrame(np.zeros((4, len(columns))), columns=columns)


def test_all_bases_cover_the_three_levels() -> None:
    bases = training_base.all_bases()
    assert len(bases) == 1 + len(MATERIAL_GROUPS) + len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)
    assert [b.level for b in bases].count(LEVEL_DHI) == 1
    assert [b.level for b in bases].count(LEVEL_DM) == len(MATERIAL_GROUPS)
    assert [b.level for b in bases].count(LEVEL_DLO) == len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)


def test_training_base_ids_are_unique_and_round_trip() -> None:
    ids = [training_base.training_base_id(base) for base in training_base.all_bases()]
    assert len(set(ids)) == len(ids)
    for base, name in zip(training_base.all_bases(), ids):
        assert training_base.parse_training_base_id(name) == base


def test_training_base_id_survives_the_underscore_material() -> None:
    assert training_base.parse_training_base_id("dm_conv_steel") == training_base.TrainingBase(LEVEL_DM, "conv_steel")
    assert training_base.parse_training_base_id("dlo_conv_steel_t2") == training_base.TrainingBase(
        LEVEL_DLO, "conv_steel", "t2"
    )


@pytest.mark.parametrize("text", ["", "dhi_extra", "dm_unknown", "dlo_ahss_t9", "dlo_ahss"])
def test_unknown_training_base_id_raises(text: str) -> None:
    with pytest.raises(ValueError, match="unknown training base"):
        training_base.parse_training_base_id(text)


def test_split_paths_follow_the_layout() -> None:
    dhi = training_base.base_split_path(training_base.TrainingBase(LEVEL_DHI), TRAIN_LABEL, GLOBAL_CUT)
    dm = training_base.base_split_path(training_base.TrainingBase(LEVEL_DM, "ahss"), TEST_LABEL, GLOBAL_CUT)
    dlo = training_base.base_split_path(training_base.TrainingBase(LEVEL_DLO, "phs", "t1"), TRAIN_LABEL, GLOBAL_CUT)
    assert (dhi.parent.name, dhi.name) == ("dhi", "train.parquet")
    assert (dm.parent.name, dm.name) == ("dm", "ahss_test.parquet")
    assert (dlo.parent.name, dlo.name) == ("pools", "pool_phs_t1.parquet")
    assert dlo == training_base.base_split_path(
        training_base.TrainingBase(LEVEL_DLO, "phs", "t1"), TEST_LABEL, GLOBAL_CUT
    )


def test_manifest_paths_match_the_written_stems() -> None:
    names = {
        training_base_io.base_manifest_path(base, split, GLOBAL_CUT).name
        for base in training_base.all_bases()
        for split in (TRAIN_LABEL, TEST_LABEL)
    }
    assert "manifest_dhi_train.parquet" in names
    assert "manifest_dm_conv_steel_test.parquet" in names
    assert "manifest_ahss_t1_train.parquet" in names
    assert len(names) == 2 * len(training_base.all_bases())


def test_dhi_full_splits_reuse_the_existing_caches() -> None:
    dhi = training_base.TrainingBase(LEVEL_DHI)
    train = training_base.catch22_cache_path(dhi, TRAIN_LABEL, 1_541_922, False, SEED, GLOBAL_CUT)
    test = training_base.catch22_cache_path(dhi, TEST_LABEL, 384_172, False, SEED, GLOBAL_CUT)
    assert train.name == "catch22_n1541922.npz"
    assert test.name == "catch22_test.npz"
    assert train.parent.name == "features" and train.parent.parent.name == "dhi"


def test_subsampled_caches_carry_the_seed() -> None:
    dhi = training_base.TrainingBase(LEVEL_DHI)
    subsampled = training_base.catch22_cache_path(dhi, TRAIN_LABEL, 5_000, True, SEED, GLOBAL_CUT)
    full = training_base.catch22_cache_path(dhi, TRAIN_LABEL, 5_000, False, SEED, GLOBAL_CUT)
    assert subsampled.name == "catch22_train_n5000_seed42.npz"
    assert subsampled != full


def test_cache_names_are_unique_across_bases_and_splits() -> None:
    paths = [
        training_base.catch22_cache_path(base, split, 1000, subsampled, SEED, GLOBAL_CUT)
        for base in training_base.all_bases()
        for split in (TRAIN_LABEL, TEST_LABEL)
        for subsampled in (False, True)
    ]
    assert len(set(paths)) == len(paths)


def test_dm_and_dlo_caches_name_their_partition() -> None:
    dm = training_base.catch22_cache_path(
        training_base.TrainingBase(LEVEL_DM, "phs"), TRAIN_LABEL, 600, False, SEED, GLOBAL_CUT
    )
    dlo = training_base.catch22_cache_path(
        training_base.TrainingBase(LEVEL_DLO, "ahss", "t2"), TEST_LABEL, 123, False, SEED, GLOBAL_CUT
    )
    assert dm.name == "catch22_phs_train_n600.npz"
    assert dlo.name == "catch22_ahss_t2_test_n123.npz"


def test_subsample_positions_keeps_identity_when_nothing_is_drawn() -> None:
    keep = np.array([1, 4, 9])
    assert feat.subsample_positions(keep, 10, None, SEED) is keep
    assert feat.subsample_positions(keep, 10, 5, SEED) is keep
    assert feat.subsample_positions(None, 10, 20, SEED) is None


def test_subsample_positions_draws_within_the_manifest_selection() -> None:
    keep = np.arange(0, 100, 2)
    drawn = feat.subsample_positions(keep, 100, 10, SEED)
    assert len(drawn) == 10
    assert set(drawn).issubset(set(keep))
    assert list(drawn) == sorted(drawn)
    assert np.array_equal(drawn, feat.subsample_positions(keep, 100, 10, SEED))


def test_batch_selection_is_relative_to_the_batch_start() -> None:
    keep = np.array([3, 17, 42])
    assert np.array_equal(feat.batch_selection(keep, 10, 10), np.array([7]))
    assert len(feat.batch_selection(keep, 20, 10)) == 0
    assert feat.batch_selection(None, 0, 10) is None


def test_catch22_streaming_names_an_empty_selection(tmp_path) -> None:
    source = tmp_path / "empty_selection.parquet"
    pd.DataFrame({column: [0.0, 1.0] for column in CHANNEL_COLUMNS}).to_parquet(source, index=False)

    with pytest.raises(ValueError, match=r"empty_selection\.parquet"):
        feat.extract_catch22_streaming(source, np.array([99]), 1, "catch22 empty")


def test_shared_feature_space_accepts_the_reference_frame(
    feature_frame: pd.DataFrame, meta_columns: list[str]
) -> None:
    feat.assert_shared_feature_space(feature_frame, meta_columns, "reference", feat.FEATURE_SPACE_FULL)


def test_shared_feature_space_rejects_a_differing_metadata_tail(
    feature_frame: pd.DataFrame, meta_columns: list[str]
) -> None:
    renamed = feature_frame.rename(columns={meta_columns[0]: "foreign"})
    with pytest.raises(AssertionError, match="metadata columns differ"):
        feat.assert_shared_feature_space(renamed, meta_columns, "foreign", feat.FEATURE_SPACE_FULL)


def test_shared_feature_space_rejects_sample_id(feature_frame: pd.DataFrame, meta_columns: list[str]) -> None:
    leaked = feature_frame.rename(columns={meta_columns[-1]: SAMPLE_ID_COLUMN})
    with pytest.raises(AssertionError, match=SAMPLE_ID_COLUMN):
        feat.assert_shared_feature_space(
            leaked, [*meta_columns[:-1], SAMPLE_ID_COLUMN], "leaked", feat.FEATURE_SPACE_FULL
        )


def test_numeric_frame_rejects_a_surviving_category() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": pd.Series(["x", "y"], dtype="category")})
    with pytest.raises(AssertionError, match="non-numeric columns"):
        feat.assert_numeric_frame(frame, "test base")
    feat.assert_numeric_frame(frame.assign(b=[0.0, 1.0]), "test base")


def test_global_proba_places_a_missing_class_column() -> None:
    proba = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    placed = feat.to_global_proba(proba, np.array([0, 1, 3]))
    assert placed.shape == (2, len(FOUR_CLASSES))
    assert np.array_equal(placed[:, 2], np.zeros(2))
    assert np.array_equal(placed[:, [0, 1, 3]], proba)


def test_encode_labels_rejects_an_unknown_class() -> None:
    assert list(feat.encode_labels(pd.Series(["OK", "Critical Error"]))) == [0, 2]
    with pytest.raises(ValueError, match="unknown classes"):
        feat.encode_labels(pd.Series(["OK", "Unknown Class"]))


def test_class_counts_report_absent_classes_as_zero() -> None:
    counts = training_base.class_counts(np.array([0, 0, 3]))
    assert counts == {"OK": 2, "Burnt Spot": 0, "Critical Error": 0, "Surface Defect": 1}


def artifact_inputs() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict, dict]:
    predictions = pd.DataFrame({SAMPLE_ID_COLUMN: ["a", "b"], "y_true": [0, 1], "y_pred": [0, 0]})
    X_train = pd.DataFrame({"c22_0": [0.1, 0.2], "meta_0": [1.0, 2.0]})
    return predictions, X_train, np.array([0, 1]), {"training_base": "dhi"}, {"balanced_accuracy": 0.5}


@pytest.mark.parametrize("with_context", [True, False])
def test_artifacts_are_written_with_metrics_last(tmp_path, monkeypatch, with_context) -> None:
    predictions, X_train, y_train, manifest, metrics = artifact_inputs()

    def refuse_metrics(out_dir, record):
        raise RuntimeError("abort before metrics")

    monkeypatch.setattr(training_base_io, "write_metrics", refuse_metrics)
    context = (X_train, y_train) if with_context else None
    with pytest.raises(RuntimeError, match="abort"):
        training_base.write_training_base_artifacts(tmp_path, predictions, manifest, metrics, context=context)

    assert not (tmp_path / METRICS_FILE).exists()
    for name in (PREDICTIONS_FILE, MANIFEST_FILE):
        assert (tmp_path / name).exists()
    assert (tmp_path / TABPFN_ICL_ARTIFACT_FILE).exists() is with_context


def test_artifacts_are_complete_and_readable(tmp_path) -> None:
    predictions, X_train, y_train, manifest, metrics = artifact_inputs()
    training_base.write_training_base_artifacts(tmp_path, predictions, manifest, metrics, context=(X_train, y_train))

    for name in (PREDICTIONS_FILE, TABPFN_ICL_ARTIFACT_FILE, MANIFEST_FILE, METRICS_FILE):
        assert (tmp_path / name).exists()
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / PREDICTIONS_FILE), predictions)
    with np.load(tmp_path / TABPFN_ICL_ARTIFACT_FILE, allow_pickle=True) as context:
        assert np.array_equal(context["X"], X_train.to_numpy())
        assert np.array_equal(context["y"], y_train)
        assert list(context["columns"]) == list(X_train.columns)


def test_write_training_base_artifacts_writes_predictions_train_before_metrics(tmp_path, monkeypatch) -> None:
    predictions, X_train, y_train, manifest, metrics = artifact_inputs()
    predictions_train = pd.DataFrame({SAMPLE_ID_COLUMN: ["r0", "r1", "r2"], "y_true": [0, 1, 2], "y_pred": [0, 1, 1]})

    def refuse_metrics(out_dir, record):
        raise RuntimeError("abort before metrics")

    monkeypatch.setattr(training_base_io, "write_metrics", refuse_metrics)
    with pytest.raises(RuntimeError, match="abort"):
        training_base.write_training_base_artifacts(
            tmp_path, predictions, manifest, metrics, context=(X_train, y_train), predictions_train=predictions_train
        )

    assert not (tmp_path / METRICS_FILE).exists()
    assert (tmp_path / PREDICTIONS_TRAIN_FILE).exists()


def test_write_training_base_artifacts_default_writes_no_predictions_train_file(tmp_path) -> None:
    predictions, X_train, y_train, manifest, metrics = artifact_inputs()
    training_base.write_training_base_artifacts(tmp_path, predictions, manifest, metrics, context=(X_train, y_train))
    assert not (tmp_path / PREDICTIONS_TRAIN_FILE).exists()


def fit_predict_inputs() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    X_train = pd.DataFrame({"f0": [0.0, 1.0, 2.0, 3.0]})
    y_train = np.array([0, 1, 2, 3])
    X_test = pd.DataFrame({"f0": [0.0, 1.0]})
    y_test = np.array([0, 1])
    test_sample_ids = np.array(["t0", "t1"])
    train_sample_ids = np.array(["r0", "r1", "r2", "r3"])
    return X_train, y_train, X_test, y_test, test_sample_ids, train_sample_ids


def test_fit_predict_default_returns_the_same_three_fields_without_a_train_key(monkeypatch) -> None:
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeTrainableClassifier()
    )
    X_train, y_train, X_test, y_test, test_sample_ids, _train_ids = fit_predict_inputs()
    base = training_base.TrainingBase(LEVEL_DHI)

    result = training_base.fit_predict(base, X_train, y_train, X_test, y_test, test_sample_ids, SEED, "fit_with_cache")

    assert result._fields == ("metrics", "predictions", "predictions_train")
    assert result.predictions_train is None
    assert training_base.TRAIN_BLOCK_KEY not in result.metrics
    assert list(result.predictions[SAMPLE_ID_COLUMN]) == list(test_sample_ids)


def test_fit_predict_with_train_sample_ids_adds_only_the_train_key(monkeypatch) -> None:
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeTrainableClassifier()
    )
    X_train, y_train, X_test, y_test, test_sample_ids, train_sample_ids = fit_predict_inputs()
    base = training_base.TrainingBase(LEVEL_DHI)

    metrics_off, predictions_off, _ = training_base.fit_predict(
        base, X_train, y_train, X_test, y_test, test_sample_ids, SEED, "fit_with_cache"
    )
    metrics_on, _predictions_on, predictions_train = training_base.fit_predict(
        base,
        X_train,
        y_train,
        X_test,
        y_test,
        test_sample_ids,
        SEED,
        "fit_with_cache",
        train_sample_ids,
    )

    assert set(metrics_on) - set(metrics_off) == {training_base.TRAIN_BLOCK_KEY}
    for key in metrics_off:
        if key in ("fit_seconds", "predict_seconds"):
            continue
        assert metrics_on[key] == metrics_off[key]

    train_block = metrics_on[training_base.TRAIN_BLOCK_KEY]
    y_pred_train = FakeTrainableClassifier().fit(X_train, y_train).predict_proba(X_train).argmax(axis=1)
    expected_keys = (set(training_base.confusion_metrics(y_train, y_pred_train)) - {"test_class_counts"}) | {
        "class_counts",
        "n_rows",
        "predict_seconds",
    }
    assert set(train_block) == expected_keys
    assert train_block["n_rows"] == len(X_train)
    assert train_block["class_counts"] == training_base.class_counts(y_train)

    assert list(predictions_train.columns) == list(predictions_off.columns)
    assert len(predictions_train) == len(X_train)
    assert list(predictions_train[SAMPLE_ID_COLUMN]) == list(train_sample_ids)


def test_run_base_predict_train_writes_the_training_side_artifact(tmp_path, monkeypatch) -> None:
    X_train, y_train, X_test, y_test, test_sample_ids, train_sample_ids = fit_predict_inputs()
    frames = training_base.TrainingBaseFrames(
        X_train,
        y_train,
        X_test,
        y_test,
        pd.DataFrame({SAMPLE_ID_COLUMN: train_sample_ids}),
        pd.DataFrame({SAMPLE_ID_COLUMN: test_sample_ids}),
        0.01,
    )
    monkeypatch.setattr(training_base, "load_training_base_frames", lambda *args, **kwargs: frames)
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeTrainableClassifier()
    )

    out_dir = tmp_path / "dhi"
    metrics, predictions = training_base.run_base(
        training_base.TrainingBase(LEVEL_DHI),
        GLOBAL_CUT,
        SEED,
        out_dir,
        None,
        -1,
        "fit_with_cache",
        feat.FEATURE_SPACE_FULL,
        predict_train=True,
    )

    assert (out_dir / PREDICTIONS_TRAIN_FILE).exists()
    written = pd.read_parquet(out_dir / PREDICTIONS_TRAIN_FILE)
    assert len(written) == len(X_train)
    assert list(written[SAMPLE_ID_COLUMN]) == list(train_sample_ids)
    written_metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert training_base.TRAIN_BLOCK_KEY in written_metrics
    assert isinstance(metrics, dict) and isinstance(predictions, pd.DataFrame)


def test_run_base_default_writes_no_training_side_artifact(tmp_path, monkeypatch) -> None:
    X_train, y_train, X_test, y_test, test_sample_ids, train_sample_ids = fit_predict_inputs()
    frames = training_base.TrainingBaseFrames(
        X_train,
        y_train,
        X_test,
        y_test,
        pd.DataFrame({SAMPLE_ID_COLUMN: train_sample_ids}),
        pd.DataFrame({SAMPLE_ID_COLUMN: test_sample_ids}),
        0.01,
    )
    monkeypatch.setattr(training_base, "load_training_base_frames", lambda *args, **kwargs: frames)
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeTrainableClassifier()
    )

    out_dir = tmp_path / "dhi"
    training_base.run_base(
        training_base.TrainingBase(LEVEL_DHI),
        GLOBAL_CUT,
        SEED,
        out_dir,
        None,
        -1,
        "fit_with_cache",
        feat.FEATURE_SPACE_FULL,
    )

    assert not (out_dir / PREDICTIONS_TRAIN_FILE).exists()
    written_metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert training_base.TRAIN_BLOCK_KEY not in written_metrics


def test_load_training_base_frames_routes_train_and_test_and_maps_the_fields(monkeypatch) -> None:
    calls = []

    def fake_load_base_split(base, split, ctx, n_rows, restrict_ids=None, **kw):
        calls.append((split, n_rows, restrict_ids))
        frame = pd.DataFrame({"f0": [1.0, 2.0]})
        meta = pd.DataFrame({SAMPLE_ID_COLUMN: [f"{split}0", f"{split}1"]})
        return frame, np.array([0, 1]), meta

    monkeypatch.setattr(training_base, "shared_encoding", lambda cut: ({}, []))
    monkeypatch.setattr(training_base, "load_base_split", fake_load_base_split)
    monkeypatch.setattr(training_base, "assert_shared_feature_space", lambda *a, **kw: None)
    monkeypatch.setattr(training_base, "assert_numeric_frame", lambda *a, **kw: None)
    monkeypatch.setattr(training_base, "to_tabpfn_numeric", lambda features, levels: features)

    frames = training_base.load_training_base_frames(training_base.TrainingBase(LEVEL_DHI), FULL_CONTEXT, 7, {"t1"})

    assert calls == [(TRAIN_LABEL, 7, {"t1"}), (TEST_LABEL, None, None)]
    assert list(frames.test_meta[SAMPLE_ID_COLUMN]) == [f"{TEST_LABEL}0", f"{TEST_LABEL}1"]
    assert np.array_equal(frames.y_train, np.array([0, 1]))
    assert frames.feature_seconds >= 0.0


def test_load_training_base_frames_rejects_diverging_feature_columns(monkeypatch) -> None:
    def fake_load_base_split(base, split, ctx, n_rows, restrict_ids=None, **kw):
        column = "f_train" if split == TRAIN_LABEL else "f_test"
        return pd.DataFrame({column: [1.0]}), np.array([0]), pd.DataFrame({SAMPLE_ID_COLUMN: ["a"]})

    monkeypatch.setattr(training_base, "shared_encoding", lambda cut: ({}, []))
    monkeypatch.setattr(training_base, "load_base_split", fake_load_base_split)
    monkeypatch.setattr(training_base, "assert_shared_feature_space", lambda *a, **kw: None)

    with pytest.raises(AssertionError, match="feature spaces differ"):
        training_base.load_training_base_frames(training_base.TrainingBase(LEVEL_DHI), FULL_CONTEXT, None)


def test_load_training_base_frames_names_the_test_side_first_when_both_feature_spaces_are_broken(monkeypatch) -> None:

    def fake_load_base_split(base, split, ctx, n_rows, restrict_ids=None, **kw):
        return pd.DataFrame({"only_col": [1.0]}), np.array([0]), pd.DataFrame({SAMPLE_ID_COLUMN: ["a"]})

    monkeypatch.setattr(training_base, "shared_encoding", lambda cut: ({}, ["meta_0"]))
    monkeypatch.setattr(training_base, "load_base_split", fake_load_base_split)

    with pytest.raises(AssertionError, match=r" test: metadata columns differ"):
        training_base.load_training_base_frames(training_base.TrainingBase(LEVEL_DHI), FULL_CONTEXT, None)


def test_confusion_metrics_carry_the_training_base_canon() -> None:
    y_test = np.array([0, 1, 2, 3, 0])
    y_pred = np.array([0, 1, 2, 3, 1])

    metrics = training_base.confusion_metrics(y_test, y_pred)

    assert metrics["class_order"] == list(FOUR_CLASSES)
    assert metrics["test_class_counts"][FOUR_CLASSES[0]] == 2
    assert sum(sum(row) for row in metrics["confusion_matrix"]) == len(y_test)
    assert set(metrics) >= {"balanced_accuracy", "f1_macro", "mcc", "recall_per_class", "f1_per_class"}


def test_predict_side_returns_the_confusion_block_the_frame_and_the_predict_duration() -> None:
    X_train, y_train, X_test, y_test, test_sample_ids, _train_ids = fit_predict_inputs()
    clf = FakeTrainableClassifier().fit(X_train, y_train)

    side = training_base.predict_side(clf, X_test, y_test, test_sample_ids)

    y_pred = clf.predict_proba(X_test).argmax(axis=1)
    assert side.confusion == training_base.confusion_metrics(y_test, y_pred)
    assert list(side.predictions[SAMPLE_ID_COLUMN]) == list(test_sample_ids)
    assert list(side.predictions["y_pred"]) == list(y_pred)
    assert side.predict_seconds >= 0.0


def test_predict_side_places_a_missing_class_column_before_the_argmax() -> None:
    X_train, y_train, X_test, y_test, test_sample_ids, _train_ids = fit_predict_inputs()
    clf = FakeTrainableClassifier(classes=[0, 2]).fit(X_train, y_train)

    side = training_base.predict_side(clf, X_test, y_test, test_sample_ids)

    proba_columns = [column for column in side.predictions.columns if column.startswith("proba_")]
    assert len(proba_columns) == len(FOUR_CLASSES)
    assert set(side.predictions["y_pred"]) <= {0, 2}


def test_predictions_frame_has_one_proba_column_per_class() -> None:
    proba = np.full((2, len(FOUR_CLASSES)), 0.25)

    frame = training_base.predictions_frame(np.array(["a", "b"]), np.array([0, 1]), np.array([1, 1]), proba)

    assert list(frame[SAMPLE_ID_COLUMN]) == ["a", "b"]
    expected = [f"proba_{name.replace(' ', '_')}" for name in FOUR_CLASSES]
    assert [column for column in frame.columns if column.startswith("proba_")] == expected
    assert list(frame["y_pred"]) == [1, 1]


def write_ids_parquet(path, sample_ids: list[str]) -> None:
    pd.DataFrame({SAMPLE_ID_COLUMN: sample_ids}).to_parquet(path, index=False)


def test_positions_for_ids_tolerates_a_partial_hit(tmp_path) -> None:
    source = tmp_path / "part.parquet"
    write_ids_parquet(source, ["a", "b", "c"])
    assert list(feat.positions_for_ids(source, {"b", "zzz"})) == [1]


def catch22_frame() -> pd.DataFrame:
    names = get_catch22_feature_names(CHANNEL_COLUMNS)
    return pd.DataFrame(np.zeros((4, len(names))), columns=names)


def test_build_features_in_the_ablation_mode_returns_only_the_catch22_block() -> None:
    catch22 = np.arange(6, dtype=float).reshape(2, 3)
    names = ["c22_a", "c22_b", "c22_c"]
    meta = pd.DataFrame({"total_thickness": [1.0, 2.0], SAMPLE_ID_COLUMN: ["a:1", "a:2"]})

    features = feat.build_features(catch22, names, meta, feat.FEATURE_SPACE_CATCH22)

    assert list(features.columns) == names
    assert np.array_equal(features.to_numpy(), catch22)


def test_shared_feature_space_accepts_the_catch22_frame() -> None:
    feat.assert_shared_feature_space(catch22_frame(), [], "ablation", feat.FEATURE_SPACE_CATCH22)


def test_shared_feature_space_rejects_catch22_columns_in_the_wrong_order() -> None:
    swapped = catch22_frame()
    columns = list(swapped.columns)
    columns[0], columns[-1] = columns[-1], columns[0]
    with pytest.raises(AssertionError, match="catch22 columns differ at 2 positions"):
        feat.assert_shared_feature_space(swapped[columns], [], "swapped", feat.FEATURE_SPACE_CATCH22)


def test_cache_name_does_not_depend_on_the_feature_space() -> None:
    assert "feature_space" not in inspect.signature(training_base.catch22_cache_path).parameters


def test_classes_after_drop_keeps_the_global_order() -> None:
    assert training_base.classes_after_drop(None) == tuple(FOUR_CLASSES)
    assert training_base.classes_after_drop([CRITICAL_ERROR_LABEL]) == ("OK", "Burnt Spot", "Surface Defect")


def test_classes_after_drop_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown classes"):
        training_base.classes_after_drop(["Critical error"])


def test_classes_after_drop_refuses_to_drop_everything() -> None:
    with pytest.raises(ValueError, match="no class left"):
        training_base.classes_after_drop(list(FOUR_CLASSES))


def test_the_run_dir_tag_names_only_a_restricted_run() -> None:
    assert training_base.run_dir_tag(FOUR_CLASSES) == ""
    assert (
        training_base.run_dir_tag(training_base.classes_after_drop([CRITICAL_ERROR_LABEL])) == training_base.NO_CE_TAG
    )
    assert training_base.run_dir_tag(training_base.classes_after_drop(["Burnt Spot"])) == "no_burnt_spot"


def test_default_out_dir_carries_the_class_tag() -> None:
    three = training_base.classes_after_drop([CRITICAL_ERROR_LABEL])
    assert training_base.default_out_dir().name.startswith(f"{training_base.RUN_DIR_PREFIX}2")
    assert training_base.default_out_dir(classes=three).name.startswith(
        f"{training_base.RUN_DIR_PREFIX}{training_base.NO_CE_TAG}_2"
    )


def test_the_shared_cli_options_keep_their_documented_defaults_and_help() -> None:
    parser = argparse.ArgumentParser()
    training_base.add_shared_cli_args(parser)

    args = parser.parse_args([])
    assert (args.cut, args.seed, args.n_jobs) == (GLOBAL_CUT, RANDOM_STATE, -1)

    rendered = " ".join(parser.format_help().split())
    for text in (
        f"Thickness cut (default {GLOBAL_CUT}).",
        f"Seed (default {RANDOM_STATE}).",
        "catch22 joblib jobs (default -1).",
    ):
        assert text in rendered


@pytest.fixture
def class_split(tmp_path, monkeypatch) -> tuple[Path, list[Path]]:
    path = tmp_path / "side.parquet"
    pd.DataFrame({SAMPLE_ID_COLUMN: ["s0", "s1", "s2", "s3"], DEFECT_GROUP_COL: list(FOUR_CLASSES)}).to_parquet(
        path, index=False
    )
    cache_paths: list[Path] = []

    def fake_extract(source, cache_path, keep, n_rows, n_jobs):
        cache_paths.append(cache_path)
        return np.zeros((n_rows, 1)), ["c22_0"]

    for module in (training_base_io, training_base):
        monkeypatch.setattr(module, "base_split_path", lambda base, split, cut: path)
    monkeypatch.setattr(training_base_io, "manifest_side_positions", lambda base, split, cut: None)
    monkeypatch.setattr(training_base, "get_or_extract_catch22_split", fake_extract)
    return path, cache_paths


def load_side(**kwargs):
    return training_base.load_base_split(
        training_base.TrainingBase(LEVEL_DHI),
        TRAIN_LABEL,
        training_base.LoadContext(GLOBAL_CUT, SEED, 1, feat.FEATURE_SPACE_CATCH22),
        None,
        **kwargs,
    )


def test_the_default_class_list_loads_every_row(class_split) -> None:
    features, labels, meta = load_side()
    assert list(meta[SAMPLE_ID_COLUMN]) == ["s0", "s1", "s2", "s3"]
    assert list(labels) == [0, 1, 2, 3]
    assert len(features) == 4


def test_the_split_path_drops_the_rows_of_a_dropped_class(class_split) -> None:
    features, labels, meta = load_side(classes=training_base.classes_after_drop([CRITICAL_ERROR_LABEL]))
    assert list(meta[SAMPLE_ID_COLUMN]) == ["s0", "s1", "s3"]
    assert list(labels) == [0, 1, 3]
    assert len(features) == 3


def test_the_class_filter_also_cuts_a_restricted_row_set(class_split) -> None:
    _features, labels, meta = load_side(
        restrict_ids={"s1", "s2"}, classes=training_base.classes_after_drop([CRITICAL_ERROR_LABEL])
    )
    assert list(meta[SAMPLE_ID_COLUMN]) == ["s1"]
    assert list(labels) == [1]


def test_the_split_path_reports_the_removed_rows_per_class(class_split) -> None:
    removed: dict[str, int] = {}
    load_side(classes=training_base.classes_after_drop([CRITICAL_ERROR_LABEL]), rows_removed_by_class=removed)
    assert removed == {CRITICAL_ERROR_LABEL: 1}


def test_the_class_filter_keeps_the_four_class_cache(class_split) -> None:
    path, cache_paths = class_split
    load_side()
    load_side(classes=training_base.classes_after_drop([CRITICAL_ERROR_LABEL]))
    assert cache_paths[0] == cache_paths[1]
    assert cache_paths[0].parent.parent == path.parent


def test_run_base_records_the_class_list_and_the_removed_rows(tmp_path, monkeypatch) -> None:
    X_train, y_train, X_test, y_test, test_sample_ids, train_sample_ids = fit_predict_inputs()
    inside = y_train != FOUR_CLASSES.index(CRITICAL_ERROR_LABEL)
    three = training_base.classes_after_drop([CRITICAL_ERROR_LABEL])
    frames = training_base.TrainingBaseFrames(
        X_train[inside],
        y_train[inside],
        X_test,
        y_test,
        pd.DataFrame({SAMPLE_ID_COLUMN: train_sample_ids[inside]}),
        pd.DataFrame({SAMPLE_ID_COLUMN: test_sample_ids}),
        0.01,
        {CRITICAL_ERROR_LABEL: {TRAIN_LABEL: 1, TEST_LABEL: 0}},
    )
    monkeypatch.setattr(training_base, "load_training_base_frames", lambda *args, **kwargs: frames)
    monkeypatch.setattr(
        training_base,
        "build_training_base_classifier",
        lambda seed, fit_mode: FakeTrainableClassifier(classes=[0, 1, 3]),
    )

    out_dir = tmp_path / "dhi"
    metrics, predictions = training_base.run_base(
        training_base.TrainingBase(LEVEL_DHI),
        GLOBAL_CUT,
        SEED,
        out_dir,
        None,
        -1,
        "fit_with_cache",
        feat.FEATURE_SPACE_FULL,
        classes=three,
    )

    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["classes"] == list(three)
    assert metrics["classes"] == list(three)
    assert metrics["config"]["rows_removed_by_class"] == {CRITICAL_ERROR_LABEL: {TRAIN_LABEL: 1, TEST_LABEL: 0}}
    assert metrics["train_class_counts"][CRITICAL_ERROR_LABEL] == 0
    assert (predictions["proba_Critical_Error"] == 0.0).all()


def test_run_base_of_the_four_class_run_reports_no_removed_rows(tmp_path, monkeypatch) -> None:
    X_train, y_train, X_test, y_test, test_sample_ids, train_sample_ids = fit_predict_inputs()
    frames = training_base.TrainingBaseFrames(
        X_train,
        y_train,
        X_test,
        y_test,
        pd.DataFrame({SAMPLE_ID_COLUMN: train_sample_ids}),
        pd.DataFrame({SAMPLE_ID_COLUMN: test_sample_ids}),
        0.01,
    )
    monkeypatch.setattr(training_base, "load_training_base_frames", lambda *args, **kwargs: frames)
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeTrainableClassifier()
    )

    out_dir = tmp_path / "dhi"
    metrics, _predictions = training_base.run_base(
        training_base.TrainingBase(LEVEL_DHI),
        GLOBAL_CUT,
        SEED,
        out_dir,
        None,
        -1,
        "fit_with_cache",
        feat.FEATURE_SPACE_FULL,
    )

    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["classes"] == list(FOUR_CLASSES)
    assert metrics["config"]["rows_removed_by_class"] == {}


def test_run_base_routes_a_baseline_name_to_the_baseline_path(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_run_baseline_base(base, cut, seed, out_dir, n_train_rows, estimator, train_restrict_ids=None):
        calls.append((estimator, train_restrict_ids, out_dir))
        return {}, None

    monkeypatch.setattr(baseline_arm, "run_baseline_base", fake_run_baseline_base)
    monkeypatch.setattr(
        training_base, "load_training_base_frames", lambda *a, **k: pytest.fail("baseline path loads features")
    )

    training_base.run_base(
        training_base.TrainingBase(LEVEL_DHI),
        GLOBAL_CUT,
        SEED,
        tmp_path,
        None,
        -1,
        "fit_with_cache",
        feat.FEATURE_SPACE_FULL,
        estimator=POINT_ESTIMATOR,
    )

    assert calls == [(POINT_ESTIMATOR, None, tmp_path)]


def test_run_base_rejects_an_estimator_that_is_neither_baseline_nor_tabpfn(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        training_base, "load_training_base_frames", lambda *a, **k: pytest.fail("load path for unknown estimator")
    )

    with pytest.raises(ValueError, match="unknown estimator"):
        training_base.run_base(
            training_base.TrainingBase(LEVEL_DHI),
            GLOBAL_CUT,
            SEED,
            tmp_path,
            None,
            -1,
            "fit_with_cache",
            feat.FEATURE_SPACE_FULL,
            estimator="xgboost",
        )


def test_default_out_dir_names_the_estimator_for_baselines_only() -> None:
    model_dir = training_base.default_out_dir()
    baseline_dir = training_base.default_out_dir(estimator=training_base_io.MAJORITY_ESTIMATOR)

    assert model_dir.name.startswith(training_base.RUN_DIR_PREFIX)
    assert training_base_io.MAJORITY_ESTIMATOR not in model_dir.name
    assert (
        baseline_dir.name
        == f"{training_base.RUN_DIR_PREFIX}{training_base_io.MAJORITY_ESTIMATOR}_{model_dir.name.rsplit('_', 1)[-1]}"
    )
    assert baseline_dir.parent == model_dir.parent


def test_the_run_dir_gets_exactly_one_name_part() -> None:
    three = training_base.classes_after_drop([CRITICAL_ERROR_LABEL])
    assert training_base.run_dir_suffix() == ""
    assert (
        training_base.run_dir_suffix(training_base_io.MAJORITY_ESTIMATOR) == f"{training_base_io.MAJORITY_ESTIMATOR}_"
    )
    assert training_base.run_dir_suffix(classes=three) == f"{training_base.NO_CE_TAG}_"


def test_run_base_refuses_a_baseline_without_all_four_classes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(baseline_arm, "run_baseline_base", lambda *a, **k: pytest.fail("blocked combination"))

    with pytest.raises(ValueError, match="baselines need all four classes"):
        training_base.run_base(
            training_base.TrainingBase(LEVEL_DHI),
            GLOBAL_CUT,
            SEED,
            tmp_path,
            None,
            -1,
            "fit_with_cache",
            feat.FEATURE_SPACE_FULL,
            classes=training_base.classes_after_drop([CRITICAL_ERROR_LABEL]),
            estimator=training_base_io.MAJORITY_ESTIMATOR,
        )
