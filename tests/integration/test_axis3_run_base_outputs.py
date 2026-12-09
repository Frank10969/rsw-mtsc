from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from axes.axis3_heterogeneity.core import base_features, training_base
from axes.axis3_heterogeneity.core.training_base import parse_training_base_id, run_base
from lib.constants import SAMPLE_ID_COLUMN
from lib.splits.axis3 import FOUR_CLASSES, GLOBAL_CUT, MATERIAL_GROUP_COL, SPLITS_KIND, TEST_LABEL, TRAIN_LABEL
from lib.splits.axis3.layout import DHI_KIND, DM_KIND, POOLS_KIND, axis3_dir
from tests.integration.test_axis3_training_base_smoke import (
    EXCLUSIONS,
    FakeTrainableClassifier,
    level_frame,
)

SEED = 42
MATERIAL = "ahss"
BIN = "t1"
BASE_IDS = ("dhi", f"dm_{MATERIAL}", f"dlo_{MATERIAL}_{BIN}")
IDENTITY_KEYS = ["training_base", "level", "material_group", "thickness_bin"]
CONFUSION_KEYS = [
    "train_class_counts",
    "class_order",
    "confusion_matrix",
    "test_class_counts",
    "recall_per_class",
    "f1_per_class",
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "f1_weighted",
    "precision_macro",
    "mcc",
    "worst_class_recall",
    "n_predicted_classes",
]
TABPFN_KEYS = [
    *IDENTITY_KEYS,
    "seed",
    "n_train",
    "n_test",
    "n_features",
    "n_estimators",
    "checkpoint_max_samples",
    "outside_validated_envelope",
    "fit_seconds",
    "predict_seconds",
    *CONFUSION_KEYS,
    "cut",
    "classes",
    "feature_space",
    "fit_mode",
    "config",
    "feature_seconds",
    "peak_ram_mb",
    "peak_vram_mb",
    "peak_vram_reserved_mb",
]
BASELINE_KEYS = [
    *IDENTITY_KEYS,
    "estimator",
    "cut",
    "feature_space",
    "seed",
    "n_train",
    "n_test",
    "feature_seconds",
    "fit_seconds",
    "predict_seconds",
    *CONFUSION_KEYS,
    "config",
    "peak_ram_mb",
]
MANIFEST_KEYS = [
    "training_base",
    "level",
    "cut",
    "feature_space",
    "classes",
    "seed",
    "{detail}",
    "config",
    "train_path",
    "test_path",
    "train_manifest",
    "test_manifest",
    "packages",
    "git_commit",
    "git_clean",
    "timestamp",
]


@pytest.fixture
def axis3_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_exclusions: Any) -> Path:
    write_exclusions(EXCLUSIONS)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeTrainableClassifier()
    )
    root = axis3_dir()
    cut_root = root / GLOBAL_CUT
    for kind in (DHI_KIND, DM_KIND, POOLS_KIND, SPLITS_KIND):
        (cut_root / kind).mkdir(parents=True)
    rng = np.random.default_rng(SEED)
    frames = {split: level_frame(split, rng) for split in (TRAIN_LABEL, TEST_LABEL)}
    for split, frame in frames.items():
        frame[MATERIAL_GROUP_COL] = MATERIAL
        frame.to_parquet(cut_root / DHI_KIND / f"{split}.parquet", index=False)
        frame.to_parquet(cut_root / DM_KIND / f"{MATERIAL}_{split}.parquet", index=False)
        frame[[SAMPLE_ID_COLUMN]].to_parquet(cut_root / SPLITS_KIND / f"manifest_dhi_{split}.parquet", index=False)
        frame[[SAMPLE_ID_COLUMN]].to_parquet(
            cut_root / SPLITS_KIND / f"manifest_dm_{MATERIAL}_{split}.parquet", index=False
        )
        frame[[SAMPLE_ID_COLUMN]].to_parquet(
            cut_root / SPLITS_KIND / f"manifest_{MATERIAL}_{BIN}_{split}.parquet", index=False
        )
    pool = pd.concat(frames.values(), ignore_index=True)
    pool.to_parquet(cut_root / POOLS_KIND / f"pool_{MATERIAL}_{BIN}.parquet", index=False)
    return tmp_path / "out"


def fit(out_dir: Path, base_id: str, **options: Any) -> dict[str, Any]:
    settings = {
        "n_train_rows": None,
        "n_jobs": 1,
        "fit_mode": "fit_preprocessors",
        "feature_space": base_features.FEATURE_SPACE_FULL,
    }
    run_base(parse_training_base_id(base_id), GLOBAL_CUT, SEED, out_dir, **{**settings, **options})
    return json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))


def expected_identity(base_id: str) -> list[Any]:
    return {
        "dhi": ["dhi", "D-HI", None, None],
        f"dm_{MATERIAL}": [f"dm_{MATERIAL}", "D-M", MATERIAL, None],
        f"dlo_{MATERIAL}_{BIN}": [f"dlo_{MATERIAL}_{BIN}", "D-LO", MATERIAL, BIN],
    }[base_id]


@pytest.mark.parametrize("base_id", BASE_IDS)
def test_tabpfn_metrics_start_with_the_identity_head_and_counts(axis3_files: Path, base_id: str) -> None:
    metrics = fit(axis3_files, base_id)

    assert list(metrics) == TABPFN_KEYS
    assert [metrics[key] for key in IDENTITY_KEYS] == expected_identity(base_id)
    assert metrics["n_train"] == 24
    assert metrics["n_test"] == 12
    assert metrics["classes"] == FOUR_CLASSES
    assert metrics["config"]["rows_removed_by_class"] == {}
    assert sorted(path.name for path in axis3_files.iterdir()) == [
        "manifest.json",
        "metrics.json",
        "predictions.parquet",
        "tabpfn_icl_context.npz",
    ]


@pytest.mark.parametrize("base_id", BASE_IDS)
@pytest.mark.parametrize("estimator", ["baseline_majority", "baseline_point"])
def test_baseline_metrics_follow_the_same_head_and_name_the_estimator(
    axis3_files: Path, base_id: str, estimator: str
) -> None:
    metrics = fit(axis3_files, base_id, estimator=estimator)

    assert list(metrics) == BASELINE_KEYS
    assert [metrics[key] for key in IDENTITY_KEYS] == expected_identity(base_id)
    assert metrics["estimator"] == estimator
    assert (metrics["cut"], metrics["feature_space"], metrics["seed"]) == (GLOBAL_CUT, "none", SEED)
    assert (metrics["n_train"], metrics["n_test"]) == (24, 12)
    assert sorted(metrics["train_class_counts"].values()) == [6, 6, 6, 6]
    assert metrics["config"] == {
        "cut": GLOBAL_CUT,
        "feature_space": "none",
        "estimator": estimator,
        "n_train_rows_requested": None,
    }
    manifest = json.loads((axis3_files / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest) == [("estimator" if key == "{detail}" else key) for key in MANIFEST_KEYS]
    assert manifest["estimator"] == estimator
    assert (axis3_files / "baseline_context.npz").exists()
    assert not (axis3_files / "tabpfn_icl_context.npz").exists()


@pytest.mark.parametrize("base_id", BASE_IDS)
def test_manifest_lists_the_base_files_relative_to_the_data_folder(axis3_files: Path, base_id: str) -> None:
    fit(axis3_files, base_id)

    manifest = json.loads((axis3_files / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest) == [("fit_mode" if key == "{detail}" else key) for key in MANIFEST_KEYS]
    assert manifest["fit_mode"] == "fit_preprocessors"
    assert (
        manifest["train_manifest"]
        .replace("\\", "/")
        .endswith(
            {
                "dhi": "splits/manifest_dhi_train.parquet",
                f"dm_{MATERIAL}": f"splits/manifest_dm_{MATERIAL}_train.parquet",
                f"dlo_{MATERIAL}_{BIN}": f"splits/manifest_{MATERIAL}_{BIN}_train.parquet",
            }[base_id]
        )
    )


@pytest.mark.parametrize("base_id", BASE_IDS)
def test_dropped_classes_are_removed_from_both_sides_and_counted(axis3_files: Path, base_id: str) -> None:
    classes = tuple(name for name in FOUR_CLASSES if name != FOUR_CLASSES[1])

    metrics = fit(axis3_files, base_id, classes=classes)

    assert metrics["classes"] == list(classes)
    assert (metrics["n_train"], metrics["n_test"]) == (18, 9)
    assert metrics["config"]["rows_removed_by_class"] == {FOUR_CLASSES[1]: {"train": 6, "test": 3}}


def test_a_baseline_rejects_dropped_classes_and_train_predictions(axis3_files: Path) -> None:
    with pytest.raises(ValueError, match="baseline"):
        fit(axis3_files, "dhi", estimator="baseline_majority", classes=FOUR_CLASSES[:3])
    with pytest.raises(ValueError, match="baseline_point: --predict-train only for tabpfn"):
        fit(axis3_files, "dhi", estimator="baseline_point", predict_train=True)
    with pytest.raises(ValueError, match="unknown estimator 'other'"):
        fit(axis3_files, "dhi", estimator="other")


SUBSETS = [
    tuple(name for bit, name in enumerate(FOUR_CLASSES) if mask >> bit & 1)
    for mask in range(1, 2 ** len(FOUR_CLASSES))
]


@pytest.mark.parametrize("classes", SUBSETS, ids=["+".join(name[:2] for name in subset) for subset in SUBSETS])
def test_metrics_of_every_class_subset_keep_their_keys_and_follow_the_predictions(
    axis3_files: Path, classes: tuple[str, ...]
) -> None:
    metrics = fit(axis3_files, "dhi", classes=classes)

    predictions = pd.read_parquet(axis3_files / "predictions.parquet")
    assert list(metrics) == TABPFN_KEYS
    assert metrics["classes"] == list(classes)
    assert metrics["class_order"] == FOUR_CLASSES
    assert metrics["n_test"] == len(predictions)
    matrix = np.asarray(metrics["confusion_matrix"])
    assert matrix.shape == (len(FOUR_CLASSES), len(FOUR_CLASSES))
    assert matrix.sum() == len(predictions)
    kept = [FOUR_CLASSES.index(name) for name in classes]
    inner = matrix[np.ix_(kept, kept)]
    assert metrics["accuracy"] == pytest.approx(float(np.trace(inner) / max(inner.sum(), 1)))
    recall = np.diag(inner) / np.maximum(inner.sum(axis=1), 1)
    present = inner.sum(axis=1) > 0
    if present.any():
        assert metrics["balanced_accuracy"] == pytest.approx(float(recall[present].mean()))
        assert metrics["worst_class_recall"] == pytest.approx(float(recall[present].min()))
    else:
        assert metrics["balanced_accuracy"] == 0.0
