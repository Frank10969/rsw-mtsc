from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from axes.axis2_architecture_scaling.core import tabpfn_subsets
from axes.axis2_architecture_scaling.core.tabpfn_subsets import (
    evaluate_tabpfn_subsets,
    load_tabpfn_subset_data,
    run_tabpfn_subsets_analysis,
)
from lib.columns import CHANNEL_COLUMNS
from lib.feature_extraction import get_catch22_feature_names, save_feature_cache
from lib.splits.axis2.subsample_creation import subsample_npz_path
from models.tabpfn.features import catch22_test_cache_path, catch22_train_cache_path

SIZE = 12
N_TEST = 6
SEED = 3
CATCH22_NAMES = get_catch22_feature_names(CHANNEL_COLUMNS)
POINTS = ["p0", "p1", "p2"]


def train_labels() -> np.ndarray:
    return np.tile([0, 1, 2], SIZE // 3)


def test_labels() -> np.ndarray:
    return np.array([0, 0, 1, 1, 2, 2])


@pytest.fixture
def axis2_dirs(tmp_path: Path, empty_exclusions: None) -> tuple[Path, Path]:
    data_dir = tmp_path / "axis2"
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    train_features = np.random.default_rng(1).normal(size=(SIZE, len(CATCH22_NAMES)))
    test_features = np.random.default_rng(2).normal(size=(N_TEST, len(CATCH22_NAMES)))
    save_feature_cache(catch22_train_cache_path(data_dir, SIZE), train_features, CATCH22_NAMES)
    save_feature_cache(catch22_test_cache_path(data_dir), test_features, CATCH22_NAMES)
    sample_path = subsample_npz_path(SIZE, data_dir)
    sample_path.parent.mkdir(parents=True)
    np.savez(
        sample_path,
        X=np.zeros((SIZE, len(CHANNEL_COLUMNS), 2)),
        y=train_labels(),
        point=np.array(["x"] * SIZE),
        local_indices=np.arange(SIZE)[::-1],
    )
    pd.DataFrame({"point": [POINTS[index % 3] for index in range(SIZE)]}).to_parquet(split_dir / "train_meta.parquet")
    pd.DataFrame({"point": [POINTS[index % 3] for index in range(N_TEST)]}).to_parquet(split_dir / "test_meta.parquet")
    np.savez(split_dir / "test.npz", X=np.zeros((N_TEST, len(CHANNEL_COLUMNS), 2)), y=test_labels())
    (split_dir / "split_meta.json").write_text(json.dumps({"classes_raw": ["a", "b", "c"]}), encoding="utf-8")
    return data_dir, split_dir


class RecordingClassifier(DummyClassifier):
    created: ClassVar[list[dict[str, Any]]] = []
    fitted_columns: ClassVar[list[list[str]]] = []

    def fit(self, X: pd.DataFrame, y: Any, sample_weight: Any = None) -> RecordingClassifier:
        type(self).fitted_columns.append(list(X.columns))
        return super().fit(X, y, sample_weight)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> type[RecordingClassifier]:
    RecordingClassifier.created = []
    RecordingClassifier.fitted_columns = []

    def build(**kwargs: Any) -> RecordingClassifier:
        RecordingClassifier.created.append(kwargs)
        return RecordingClassifier(strategy="most_frequent")

    monkeypatch.setattr(tabpfn_subsets, "build_tabpfn_icl_classifier", build)
    return RecordingClassifier


def test_subset_data_is_built_from_caches_metadata_and_the_saved_subsample(axis2_dirs: tuple[Path, Path]) -> None:
    data_dir, split_dir = axis2_dirs

    X_train, y_train, X_test, y_test, names = load_tabpfn_subset_data(SIZE, data_dir, split_dir)

    assert names == CATCH22_NAMES
    assert list(X_train.columns) == [*CATCH22_NAMES, "point"]
    assert list(X_test.columns) == list(X_train.columns)
    assert len(X_train) == SIZE
    assert len(X_test) == N_TEST
    np.testing.assert_array_equal(y_train, train_labels())
    np.testing.assert_array_equal(y_test, test_labels())
    assert list(X_train["point"][:3]) == [2.0, 1.0, 0.0]
    assert list(X_test["point"]) == [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]


def write_context(run_dir: Path, columns: list[str]) -> None:
    path = run_dir / f"n{SIZE}" / "tabpfn_icl" / "tabpfn_icl_context.npz"
    path.parent.mkdir(parents=True)
    np.savez(
        path,
        X=np.arange(SIZE * len(columns), dtype=float).reshape(SIZE, len(columns)),
        y=train_labels(),
        columns=np.array(columns, dtype=object),
    )


def test_saved_context_supplies_the_training_features(axis2_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    data_dir, split_dir = axis2_dirs
    run_dir = tmp_path / "run"
    write_context(run_dir, [*CATCH22_NAMES, "point"])

    X_train, y_train, X_test, _, _ = load_tabpfn_subset_data(SIZE, data_dir, split_dir, tabpfn_run_dir=run_dir)

    assert float(X_train.iloc[0, 0]) == 0.0
    assert float(X_train.iloc[1, 1]) == float(len(CATCH22_NAMES) + 2)
    np.testing.assert_array_equal(y_train, train_labels())
    assert list(X_test.columns) == list(X_train.columns)


def test_saved_context_with_other_columns_is_rejected(axis2_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    data_dir, split_dir = axis2_dirs
    run_dir = tmp_path / "run"
    write_context(run_dir, [*CATCH22_NAMES[:-1], "point"])

    with pytest.raises(
        ValueError,
        match=rf"rebuilt test columns \({len(CATCH22_NAMES) + 1}\) differ from training columns \({len(CATCH22_NAMES)}\) at n={SIZE}",
    ):
        load_tabpfn_subset_data(SIZE, data_dir, split_dir, tabpfn_run_dir=run_dir)


def small_frames() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    columns = [*CATCH22_NAMES[:2], "point"]
    X_train = pd.DataFrame(np.arange(18, dtype=float).reshape(6, 3), columns=columns)
    X_test = pd.DataFrame(np.arange(9, dtype=float).reshape(3, 3), columns=columns)
    return X_train, np.array([0, 0, 0, 0, 0, 1]), X_test, np.array([0, 1, 1])


def test_default_factory_gets_the_seed_and_each_subset_is_refitted(
    recorder: type[RecordingClassifier], caplog: pytest.LogCaptureFixture
) -> None:
    X_train, y_train, X_test, y_test = small_frames()

    with caplog.at_level(logging.INFO, logger="axes.axis2_architecture_scaling.core.tabpfn_subsets"):
        table = evaluate_tabpfn_subsets(
            X_train,
            y_train,
            X_test,
            y_test,
            train_size=6,
            subsets=("metadata_only", "catch22_only", "all"),
            seed=SEED,
            catch22_columns=CATCH22_NAMES[:2],
        )

    assert recorder.created == [{"seed": SEED}] * 3
    assert recorder.fitted_columns == [["point"], CATCH22_NAMES[:2], [*CATCH22_NAMES[:2], "point"]]
    assert list(table.columns) == ["train_size", "subset", "balanced_accuracy"]
    assert list(table["subset"]) == ["metadata_only", "catch22_only", "all"]
    assert list(table["train_size"]) == [6, 6, 6]
    assert list(table["balanced_accuracy"]) == [0.5, 0.5, 0.5]
    assert caplog.messages[0].startswith(f"n=6 subset=metadata_only (1 cols): balanced_accuracy={0.5:.4f} (")


def test_frames_with_different_columns_are_rejected(recorder: type[RecordingClassifier]) -> None:
    X_train, y_train, X_test, y_test = small_frames()

    with pytest.raises(ValueError, match="train and test feature columns differ"):
        evaluate_tabpfn_subsets(X_train, y_train, X_test.iloc[:, :2], y_test, train_size=6)
    assert recorder.created == []


def test_analysis_writes_the_subset_table_for_every_size(
    axis2_dirs: tuple[Path, Path], tmp_path: Path, recorder: type[RecordingClassifier]
) -> None:
    data_dir, split_dir = axis2_dirs
    out_dir = tmp_path / "out" / "subsets"

    table = run_tabpfn_subsets_analysis(
        out_dir,
        sizes=(SIZE,),
        subsets=("catch22_only", "all"),
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
    )

    written = pd.read_csv(out_dir / "a2_tabpfn_feature_subsets.csv")
    assert list(written.columns) == ["train_size", "subset", "balanced_accuracy"]
    assert list(written["subset"]) == ["catch22_only", "all"]
    assert list(written["train_size"]) == [SIZE, SIZE]
    assert list(written["balanced_accuracy"]) == list(table["balanced_accuracy"])
    assert recorder.created == [{"seed": SEED}] * 2


def test_missing_test_cache_is_rebuilt_from_the_frozen_test_split(axis2_dirs: tuple[Path, Path]) -> None:
    data_dir, split_dir = axis2_dirs
    catch22_test_cache_path(data_dir).unlink()
    seen: list[tuple[int, ...]] = []

    def extractor(X: np.ndarray, channel_names: list[str], *args: Any, **kwargs: Any) -> tuple[np.ndarray, list[str]]:
        seen.append(X.shape)
        return np.ones((len(X), len(CATCH22_NAMES))), CATCH22_NAMES

    _, _, X_test, y_test, names = load_tabpfn_subset_data(SIZE, data_dir, split_dir, extractor=extractor)

    assert seen == [(N_TEST, len(CHANNEL_COLUMNS), 2)]
    assert names == CATCH22_NAMES
    assert catch22_test_cache_path(data_dir).exists()
    assert list(X_test.iloc[:, 0]) == [1.0] * N_TEST
    np.testing.assert_array_equal(y_test, test_labels())
