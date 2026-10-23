from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("resource")

from axes.axis2_architecture_scaling.core.cell_layout import MANIFEST_FILE, METRICS_FILE
from axes.axis2_architecture_scaling.core.model_groups import BASELINE_MODELS
from axes.axis3_heterogeneity.core import baseline_arm, training_base, training_base_io
from axes.axis3_heterogeneity.core.artifact_layout import PREDICTIONS_FILE
from axes.axis3_heterogeneity.core.base_features import FEATURE_SPACE_NONE
from lib.constants import SAMPLE_ID_COLUMN
from lib.splits.axis3 import DEFECT_GROUP_COL, FOUR_CLASSES, GLOBAL_CUT, LEVEL_DHI, POINT_COLUMN, TRAIN_LABEL
from models.point_majority.estimator import PointLookupBaseline

SEED = 42
POINT_ESTIMATOR = "baseline_point"
TABPFN_ONLY_FIELDS = (
    "fit_mode",
    "balance_probabilities",
    "ignore_pretraining_limits",
    "n_estimators",
    "checkpoint_max_samples",
    "outside_validated_envelope",
)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))


def test_the_two_baseline_names_are_the_axis2_list() -> None:
    assert set(BASELINE_MODELS) == {training_base_io.MAJORITY_ESTIMATOR, POINT_ESTIMATOR}


def test_point_lookup_takes_its_points_as_an_array_without_a_cell_context() -> None:
    points = np.array(["a", "a", "a", "b", "b"])
    y = np.array([1, 1, 0, 3, 3])

    model = PointLookupBaseline().fit(y, points)
    proba = model.proba_for_points(np.array(["b", "a"]))

    assert list(model.classes_[proba.argmax(axis=1)]) == [3, 1]


def global_proba(estimator: str, y_train: np.ndarray, train_points: np.ndarray, test_points: np.ndarray) -> np.ndarray:
    clf = baseline_arm.build_baseline(estimator, y_train, train_points)
    return baseline_arm.baseline_proba(estimator, clf, test_points)


def test_point_lookup_falls_back_to_the_training_majority_for_an_unknown_point() -> None:
    train_points = np.array(["a", "a", "b"])
    y = np.array([2, 2, 0])

    proba = global_proba(POINT_ESTIMATOR, y, train_points, np.array(["never_seen", "b"]))

    assert list(proba.argmax(axis=1)) == [2, 0]


def test_point_lookup_breaks_a_tie_towards_the_lowest_class_index() -> None:
    train_points = np.array(["a", "a"])
    y = np.array([3, 1])

    proba = global_proba(POINT_ESTIMATOR, y, train_points, np.array(["a"]))

    assert proba[0].argmax() == 1
    assert proba[0][1] == pytest.approx(0.5) and proba[0][3] == pytest.approx(0.5)


def test_baseline_probabilities_are_four_wide_and_sum_to_one() -> None:
    train_points = np.array(["a", "a", "a", "b"])
    y = np.array([1, 1, 1, 3])

    for estimator in (training_base_io.MAJORITY_ESTIMATOR, POINT_ESTIMATOR):
        proba = global_proba(estimator, y, train_points, np.array(["a", "b"]))
        assert proba.shape == (2, len(FOUR_CLASSES))
        assert proba.sum(axis=1) == pytest.approx([1.0, 1.0])
        assert proba[:, 0].tolist() == [0.0, 0.0] and proba[:, 2].tolist() == [0.0, 0.0]


def test_point_lookup_probabilities_are_the_observed_class_mix_of_the_point() -> None:
    train_points = np.array(["a", "a", "a", "a"])
    y = np.array([1, 1, 1, 3])

    proba = global_proba(POINT_ESTIMATOR, y, train_points, np.array(["a"]))

    assert proba[0].tolist() == pytest.approx([0.0, 0.75, 0.0, 0.25])


def test_majority_puts_all_mass_on_the_most_frequent_training_class() -> None:
    train_points = np.array(["a", "b", "c", "d"])
    y = np.array([0, 2, 2, 3])

    proba = global_proba(training_base_io.MAJORITY_ESTIMATOR, y, train_points, np.array(["a", "z"]))

    assert proba.tolist() == [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]


def test_majority_balanced_accuracy_is_one_over_the_class_count() -> None:
    y_train = np.array([0, 0, 0, 1, 2, 3])
    y_test = np.array([0, 1, 2, 3, 3])
    proba = global_proba(
        training_base_io.MAJORITY_ESTIMATOR, y_train, np.array(list("abcdef")), np.array(list("abcde"))
    )

    metrics = training_base.confusion_metrics(y_test, proba.argmax(axis=1))

    assert metrics["balanced_accuracy"] == pytest.approx(1.0 / len(FOUR_CLASSES))


@pytest.fixture
def baseline_side(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "side.parquet"
    pd.DataFrame(
        {
            SAMPLE_ID_COLUMN: [f"s{index}" for index in range(4)],
            DEFECT_GROUP_COL: list(FOUR_CLASSES),
            POINT_COLUMN: [f"p{index}" for index in range(4)],
        }
    ).to_parquet(path, index=False)
    monkeypatch.setattr(training_base_io, "base_split_path", lambda base, split, cut: path)
    monkeypatch.setattr(training_base_io, "manifest_side_positions", lambda base, split, cut: np.array([1, 2]))
    return path


def load_baseline_side(n_rows: int | None = None, restrict_ids: set[str] | None = None) -> pd.DataFrame:
    return baseline_arm.load_baseline_meta(
        training_base.TrainingBase(LEVEL_DHI), TRAIN_LABEL, GLOBAL_CUT, n_rows, SEED, restrict_ids
    )


@pytest.mark.usefixtures("baseline_side")
def test_the_baseline_loader_takes_the_manifest_rows_and_three_columns() -> None:
    meta = load_baseline_side()

    assert list(meta[SAMPLE_ID_COLUMN]) == ["s1", "s2"]
    assert list(meta.columns) == [SAMPLE_ID_COLUMN, DEFECT_GROUP_COL, POINT_COLUMN]


@pytest.mark.usefixtures("baseline_side")
def test_the_baseline_loader_subsamples_within_the_manifest_rows() -> None:
    meta = load_baseline_side(n_rows=1)

    assert len(meta) == 1
    assert meta[SAMPLE_ID_COLUMN].iloc[0] in {"s1", "s2"}


@pytest.mark.usefixtures("baseline_side")
def test_the_baseline_loader_takes_given_ids_and_ignores_the_row_cap() -> None:
    meta = load_baseline_side(n_rows=1, restrict_ids={"s0", "s3"})

    assert list(meta[SAMPLE_ID_COLUMN]) == ["s0", "s3"]


def meta_frame(points: list[str], labels: list[str], prefix: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            SAMPLE_ID_COLUMN: [f"{prefix}{i}" for i in range(len(points))],
            DEFECT_GROUP_COL: labels,
            POINT_COLUMN: points,
        }
    )


def fake_loader(monkeypatch, train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    sides: list[str] = []

    def load(base, split, cut, n_rows, seed, restrict_ids):
        sides.append(split)
        return train if len(sides) == 1 else test

    monkeypatch.setattr(baseline_arm, "load_baseline_meta", load)
    return sides


def run_toy_baseline(tmp_path, monkeypatch, estimator: str):
    train = meta_frame(["a", "a", "b", "b"], ["OK", "OK", "Burnt Spot", "Burnt Spot"], "tr")
    test = meta_frame(["a", "b", "zz"], ["OK", "Burnt Spot", "OK"], "te")
    fake_loader(monkeypatch, train, test)
    out_dir = tmp_path / estimator
    metrics, predictions = baseline_arm.run_baseline_base(
        training_base.TrainingBase(LEVEL_DHI), GLOBAL_CUT, SEED, out_dir, None, estimator
    )
    return out_dir, metrics, predictions


@pytest.mark.parametrize("estimator", BASELINE_MODELS)
def test_baseline_training_base_writes_the_standard_artifacts(tmp_path, monkeypatch, estimator: str) -> None:
    out_dir, metrics, predictions = run_toy_baseline(tmp_path, monkeypatch, estimator)

    written = pd.read_parquet(out_dir / PREDICTIONS_FILE)
    assert list(written.columns) == [SAMPLE_ID_COLUMN, "y_true", "y_pred"] + [
        f"proba_{name.replace(' ', '_')}" for name in FOUR_CLASSES
    ]
    assert list(written[SAMPLE_ID_COLUMN]) == ["te0", "te1", "te2"]
    assert written.equals(predictions)
    assert metrics["n_test"] == 3 and metrics["n_train"] == 4


@pytest.mark.parametrize("estimator", BASELINE_MODELS)
def test_baseline_manifest_names_the_estimator_and_claims_no_tabpfn_field(
    tmp_path, monkeypatch, estimator: str
) -> None:
    out_dir, metrics, _predictions = run_toy_baseline(tmp_path, monkeypatch, estimator)

    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["estimator"] == estimator
    assert manifest["feature_space"] == FEATURE_SPACE_NONE
    assert manifest["training_base"] == "dhi"
    for field in TABPFN_ONLY_FIELDS:
        assert field not in manifest
        assert field not in manifest["config"]
        assert field not in metrics


@pytest.mark.parametrize("estimator", BASELINE_MODELS)
def test_baseline_metrics_carry_the_canon_and_the_training_class_counts(tmp_path, monkeypatch, estimator: str) -> None:
    out_dir, metrics, _predictions = run_toy_baseline(tmp_path, monkeypatch, estimator)

    written = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert written["estimator"] == estimator
    assert written["train_class_counts"] == {"OK": 2, "Burnt Spot": 2, "Critical Error": 0, "Surface Defect": 0}
    for key in ("balanced_accuracy", "f1_macro", "mcc", "confusion_matrix", "test_class_counts", "class_order"):
        assert key in written
    assert written == metrics


def test_baseline_training_base_writes_the_metrics_file_last(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        training_base_io, "write_metrics", lambda out_dir, record: (_ for _ in ()).throw(OSError("disk full"))
    )

    with pytest.raises(OSError):
        run_toy_baseline(tmp_path, monkeypatch, POINT_ESTIMATOR)

    out_dir = tmp_path / POINT_ESTIMATOR
    assert (out_dir / PREDICTIONS_FILE).exists() and (out_dir / MANIFEST_FILE).exists()
    assert not (out_dir / METRICS_FILE).exists()


def test_baseline_context_artifact_is_the_point_label_frame(tmp_path, monkeypatch) -> None:
    out_dir, _metrics, _predictions = run_toy_baseline(tmp_path, monkeypatch, POINT_ESTIMATOR)

    context = np.load(out_dir / training_base_io.BASELINE_CONTEXT_FILE, allow_pickle=True)
    assert list(context["columns"]) == [POINT_COLUMN]
    assert list(context["X"][:, 0]) == ["a", "a", "b", "b"]
    assert list(context["y"]) == [0, 0, 1, 1]
    assert not (out_dir / "tabpfn_icl_context.npz").exists()
