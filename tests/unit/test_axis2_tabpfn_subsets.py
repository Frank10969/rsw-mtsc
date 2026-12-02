from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling import run_tabpfn_subsets
from axes.axis2_architecture_scaling.core.cell_layout import PROBAS_FILE, cell_out_dir
from axes.axis2_architecture_scaling.core.tabpfn_subsets import (
    SUBSET_COLUMNS,
    SUBSETS_STEM,
    TABPFN_SUBSETS,
    evaluate_tabpfn_subsets,
    select_subset_columns,
)
from lib.columns import CHANNEL_COLUMNS
from lib.feature_extraction import get_catch22_feature_names, save_feature_cache
from lib.splits.axis2.subsample_creation import axis2_subsample_dir, size_dir
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE
from lib.splits.subsample import SUBSAMPLE_FILE, save_subsample_npz
from models.tabpfn.features import catch22_test_cache_path
from models.tabpfn.models import TABPFN_ICL_ARTIFACT_FILE

pytestmark = pytest.mark.usefixtures("empty_exclusions")

SEED = 42
CHANNELS = 3
SERIES_LENGTH = 8
CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]


def sample_columns() -> tuple[list[str], list[str], list[str]]:
    catch22_cols = get_catch22_feature_names(CHANNEL_COLUMNS)
    meta_cols = ["force_offset", "weld_energy", "total_thickness", "point"]
    return catch22_cols, meta_cols, [*catch22_cols, *meta_cols]


def test_select_subset_columns_covers_five_subsets_preserving_order() -> None:
    catch22_cols, meta_cols, all_cols = sample_columns()

    assert TABPFN_SUBSETS == ("metadata_only", "catch22_only", "all", "point_only", "without_point")
    assert select_subset_columns(all_cols, "metadata_only") == meta_cols
    assert select_subset_columns(all_cols, "catch22_only") == catch22_cols
    assert select_subset_columns(all_cols, "all") == all_cols
    assert select_subset_columns(all_cols, "point_only") == ["point"]
    assert select_subset_columns(all_cols, "without_point") == [
        *catch22_cols,
        "force_offset",
        "weld_energy",
        "total_thickness",
    ]


def test_select_subset_columns_rejects_unknown_or_empty_subset() -> None:
    _, _, all_cols = sample_columns()
    with pytest.raises(ValueError, match="unknown subset"):
        select_subset_columns(all_cols, "unknown_subset")

    with pytest.raises(ValueError, match="matched no columns"):
        select_subset_columns(["weld_energy", "total_thickness"], "point_only")


class RecordingSubsetClassifier:
    def __init__(self, log: list[tuple[list[str], list[str]]]) -> None:
        self.log = log
        self.fit_columns: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RecordingSubsetClassifier:
        self.fit_columns = list(X.columns)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred_cols = list(X.columns)
        self.log.append((self.fit_columns, pred_cols))
        # Deterministic class rules by column subset so balanced accuracy separates subsets cleanly.
        if pred_cols == ["point"]:
            return np.where(np.arange(len(X)) % 2 == 0, 0, 1)
        if any("HistogramMode" in col for col in pred_cols) and "weld_energy" not in pred_cols:
            return np.zeros(len(X), dtype=int)
        if "point" not in pred_cols:
            return np.array([0, 1, 2, 0], dtype=int)
        return np.array([0, 1, 2, 3], dtype=int)


def test_evaluate_tabpfn_subsets_refits_each_subset_and_scores_balanced_accuracy() -> None:
    catch22_cols, meta_cols, all_cols = sample_columns()
    rng = np.random.default_rng(0)
    X_train = pd.DataFrame(rng.normal(size=(8, len(all_cols))), columns=all_cols)
    y_train = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    X_test = pd.DataFrame(rng.normal(size=(4, len(all_cols))), columns=all_cols)
    y_test = np.array([0, 1, 2, 3])

    call_log: list[tuple[list[str], list[str]]] = []
    table = evaluate_tabpfn_subsets(
        X_train,
        y_train,
        X_test,
        y_test,
        train_size=10_000,
        estimator_factory=lambda size, seed: RecordingSubsetClassifier(call_log),
    )

    assert list(table.columns) == list(SUBSET_COLUMNS)
    assert list(table["subset"]) == list(TABPFN_SUBSETS)
    assert (table["train_size"] == 10_000).all()
    without_point_cols = [*catch22_cols, "force_offset", "weld_energy", "total_thickness"]
    assert call_log == [
        (meta_cols, meta_cols),
        (catch22_cols, catch22_cols),
        (all_cols, all_cols),
        (["point"], ["point"]),
        (without_point_cols, without_point_cols),
    ]

    scores = table.set_index("subset")["balanced_accuracy"]
    assert scores["metadata_only"] == pytest.approx(1.0)
    assert scores["catch22_only"] == pytest.approx(0.25)
    assert scores["all"] == pytest.approx(1.0)
    assert scores["point_only"] == pytest.approx(0.5)
    assert scores["without_point"] == pytest.approx(0.75)


def test_cli_runs_from_persisted_context_without_shapiq(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    run_dir = tmp_path / "run"
    out_dir = tmp_path / "out"
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    train_size = 8
    n_test = 4
    catch22_cols = get_catch22_feature_names(CHANNEL_COLUMNS)[:2]
    all_cols = [*catch22_cols, "weld_energy", "point"]

    split_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "defect_group": ["OK"] * train_size,
            "weld_energy": np.linspace(1.0, 2.0, train_size),
            "point": ["p0", "p1"] * (train_size // 2),
        }
    ).to_parquet(split_dir / "train_meta.parquet")
    pd.DataFrame(
        {
            "defect_group": CLASSES_RAW,
            "weld_energy": np.linspace(1.0, 2.0, n_test),
            "point": ["p0", "p1", "p0", "p_unseen"],
        }
    ).to_parquet(split_dir / "test_meta.parquet")
    (split_dir / SPLIT_META_FILE).write_text(
        '{"dataset_name": "synthetic", "classes_raw": ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]}',
        encoding="utf-8",
    )

    save_subsample_npz(
        np.zeros((train_size, CHANNELS, SERIES_LENGTH), dtype=np.float32),
        np.arange(train_size) % 4,
        np.array(["p0", "p1"] * (train_size // 2)),
        np.arange(train_size),
        size_dir(axis2_subsample_dir(data_dir), train_size) / SUBSAMPLE_FILE,
    )
    save_feature_cache(
        catch22_test_cache_path(data_dir),
        np.zeros((n_test, len(catch22_cols)), dtype=float),
        catch22_cols,
    )

    cell_dir = cell_out_dir(run_dir, "tabpfn_icl", train_size)
    cell_dir.mkdir(parents=True)
    np.savez_compressed(
        cell_dir / TABPFN_ICL_ARTIFACT_FILE,
        X=np.zeros((train_size, len(all_cols)), dtype=float),
        y=np.arange(train_size) % 4,
        columns=np.array(all_cols, dtype=object),
    )
    y_test = np.array([0, 1, 2, 3])
    np.savez(cell_dir / PROBAS_FILE, y_test=y_test, y_proba_test=np.full((n_test, 4), 0.25), y_pred_test=y_test)

    seen_subsets: list[list[str]] = []
    captured_params: list[dict] = []

    class FakeTabPFN:
        def __init__(self, kwargs: dict) -> None:
            self.kwargs = kwargs

        def set_params(self, **params):
            captured_params.append({**self.kwargs, **params})
            return self

        def fit(self, X, y):
            self.cols_ = list(X.columns)
            seen_subsets.append(self.cols_)
            return self

        def predict(self, X):
            assert list(X.columns) == self.cols_
            return np.array([0, 1, 2, 3], dtype=int) if "weld_energy" in self.cols_ else np.zeros(len(X), dtype=int)

    monkeypatch.setattr("models.tabpfn.models.build_tabpfn_classifier", lambda **kw: FakeTabPFN(kw), raising=False)
    run_tabpfn_subsets.main(
        [
            "--tabpfn-run-dir",
            str(run_dir),
            "--data-dir",
            str(data_dir),
            "--split-dir",
            str(split_dir),
            "--out-dir",
            str(out_dir),
            "--train-sizes",
            str(train_size),
            "--seed",
            str(SEED),
        ]
    )

    assert "shapiq" not in sys.modules
    assert len(captured_params) == len(TABPFN_SUBSETS)
    assert all(
        params["random_state"] == SEED
        and params["balance_probabilities"] is True
        and params["ignore_pretraining_limits"] is True
        and params["fit_mode"] == "fit_with_cache"
        for params in captured_params
    )
    out_csv = out_dir / f"{SUBSETS_STEM}.csv"
    assert out_csv.is_file()
    result = pd.read_csv(out_csv)
    assert list(result["subset"]) == list(TABPFN_SUBSETS)
    assert len(seen_subsets) == len(TABPFN_SUBSETS)
    assert result.set_index("subset").loc["metadata_only", "balanced_accuracy"] == pytest.approx(1.0)
    assert result.set_index("subset").loc["catch22_only", "balanced_accuracy"] == pytest.approx(0.25)


def test_cli_works_from_data_dir_without_persisted_context(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    out_dir = tmp_path / "out"
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    train_size = 8
    n_test = 4
    split_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "defect_group": ["OK"] * train_size,
            "weld_energy": np.linspace(1.0, 2.0, train_size),
            "point": ["p0", "p1"] * (train_size // 2),
        }
    ).to_parquet(split_dir / "train_meta.parquet")
    pd.DataFrame(
        {
            "defect_group": CLASSES_RAW,
            "weld_energy": np.linspace(1.0, 2.0, n_test),
            "point": ["p0", "p1", "p0", "p1"],
        }
    ).to_parquet(split_dir / "test_meta.parquet")
    (split_dir / SPLIT_META_FILE).write_text(
        '{"dataset_name": "synthetic", "classes_raw": ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]}',
        encoding="utf-8",
    )
    y_test = np.array([0, 1, 2, 3])
    np.savez(
        split_dir / SPLIT_TEST_FILE,
        X=np.zeros((n_test, CHANNELS, SERIES_LENGTH), dtype=np.float32),
        y=y_test,
        point=np.array(["p0", "p1", "p0", "p1"]),
    )
    save_subsample_npz(
        np.zeros((train_size, CHANNELS, SERIES_LENGTH), dtype=np.float32),
        np.arange(train_size) % 4,
        np.array(["p0", "p1"] * (train_size // 2)),
        np.arange(train_size),
        size_dir(axis2_subsample_dir(data_dir), train_size) / SUBSAMPLE_FILE,
    )

    fitted_widths: list[int] = []

    class FakeTabPFN:
        def set_params(self, **kwargs):
            return self

        def fit(self, X, y):
            fitted_widths.append(X.shape[1])
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    monkeypatch.setattr("models.tabpfn.models.build_tabpfn_classifier", lambda **kw: FakeTabPFN(), raising=False)
    run_tabpfn_subsets.main(
        [
            "--data-dir",
            str(data_dir),
            "--split-dir",
            str(split_dir),
            "--out-dir",
            str(out_dir),
            "--train-sizes",
            str(train_size),
        ]
    )

    result = pd.read_csv(out_dir / f"{SUBSETS_STEM}.csv")
    assert list(result["subset"]) == list(TABPFN_SUBSETS)
    assert fitted_widths == [2, 66, 68, 1, 67]
    assert result["balanced_accuracy"].tolist() == pytest.approx([0.25] * len(TABPFN_SUBSETS))
