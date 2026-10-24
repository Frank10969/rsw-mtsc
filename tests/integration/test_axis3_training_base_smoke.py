from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("resource")

from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE
from axes.axis2_architecture_scaling.core.tabpfn_cell import TABPFN_ICL_ARTIFACT_FILE
from axes.axis3_heterogeneity.core import base_features, training_base
from axes.axis3_heterogeneity.core.artifact_layout import PREDICTIONS_FILE
from axes.axis3_heterogeneity.core.training_base import run_base
from axes.axis3_heterogeneity.core.training_base_io import TrainingBase
from lib.columns import CHANNEL_COLUMNS
from lib.constants import SAMPLE_ID_COLUMN
from lib.data_loading import N_TIMEPOINTS
from lib.splits.axis3 import (
    CUTS,
    DEFECT_GROUP_COL,
    FOUR_CLASSES,
    GLOBAL_CUT,
    LEVEL_DHI,
    MATERIAL_GROUP_COL,
    SPLITS_KIND,
    TEST_LABEL,
    TRAIN_LABEL,
)
from lib.splits.axis3.layout import DHI_KIND, axis3_dir
from tests.integration.axis_smoke_support import extract_numeric_metrics
from tests.unit.axis3_fakes import FakeTrainableClassifier

SEED = 42
N_ROWS = {TRAIN_LABEL: 24, TEST_LABEL: 12}
NOISE = 0.3
N_POINTS = 3
THICKNESS_BASE, THICKNESS_STEP = 1.0, 0.1
CATCH22_COLUMNS = 66
META_FEATURES = ["total_thickness", "point"]
RTOL = 1e-6

NONDETERMINISTIC_FIELDS = {
    "fit_seconds",
    "predict_seconds",
    "feature_seconds",
    "peak_ram_mb",
    "peak_vram_mb",
    "peak_vram_reserved_mb",
}
EXCLUSIONS = """
[metadata]
columns = []
keywords = []

[axis2]
columns = ["preimpulse"]
"""

EXPECTED_METRICS: dict[str, float | int | None] = {
    "material_group": None,
    "thickness_bin": None,
    "seed": 42,
    "n_train": 24,
    "n_test": 12,
    "n_features": 68,
    "n_estimators": 1,
    "checkpoint_max_samples": 1000000,
    "accuracy": 1.0,
    "balanced_accuracy": 1.0,
    "f1_macro": 1.0,
    "f1_weighted": 1.0,
    "precision_macro": 1.0,
    "mcc": 1.0,
    "worst_class_recall": 1.0,
    "n_predicted_classes": 4.0,
}
EXPECTED_PREDICTION_COLUMNS: list[str] = [
    "sample_id",
    "y_true",
    "y_pred",
    "proba_OK",
    "proba_Burnt_Spot",
    "proba_Critical_Error",
    "proba_Surface_Defect",
]
EXPECTED_PREDICTION_LABELS: dict[str, list[int]] = {
    "y_true": [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
    "y_pred": [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
}
EXPECTED_PROBA_SUMS: list[float] = [3.0, 3.0, 3.0, 3.0]
# fmt: off
EXPECTED_CONTEXT_SUMS: list[float] = [
    5.730066223916202, -3.751157948069796, 1877.6461934307304, 58.0,
    11.819746236771104, -0.006307735228346701, 22.60700876095119, 3489.0,
    0.9908637394351679, 1592.0, 9.507665275241793, 51.0,
    0.2853194870988805, -5.984375, 6.036875, 21.026076156798815,
    139.0, 42.168229532119, 11.680851063829788, 12.042553191489361,
    0.4786020058203516, 10.939093939324035, 2.971197796042208, 3.5876356978320594,
    1594.7799019363424, 141.0, 11.688848937702184, 0.01390946976170774,
    22.62077596996245, 3088.0, 0.6730970213498623, 1699.0,
    9.433650298643343, 56.0, 0.3041573737951949, -5.666874999999999,
    2.551875, 20.972146521291783, 138.0, 42.40944582212631,
    11.936170212765957, 13.382978723404257, 0.4786020058203516, 10.917771770163352,
    3.663359680831901, 4.287129282214523, 1562.9028413690066, 63.0,
    11.746094039071831, 0.07398562508648213, 22.622027534418024, 2914.0,
    0.8139756944444444, 1900.0, 8.962196411412977, 108.0,
    0.3088799800400145, 5.64875, -1.8431250000000001, 20.996903096709573,
    143.0, 42.299402664851385, 12.021276595744682, 16.106382978723403,
    0.5154175447296094, 10.858297877178387, 27.6, 24.0,
]
# fmt: on


def level_frame(split: str, rng: np.random.Generator) -> pd.DataFrame:
    n = N_ROWS[split]
    codes = np.arange(n) % len(FOUR_CLASSES)
    t = np.linspace(0, 2 * np.pi, N_TIMEPOINTS)
    frame = pd.DataFrame(
        {
            SAMPLE_ID_COLUMN: [f"{split}{i}" for i in range(n)],
            DEFECT_GROUP_COL: [FOUR_CLASSES[code] for code in codes],
            MATERIAL_GROUP_COL: "steel",
            **dict.fromkeys(CUTS.values(), "bin0"),
            "total_thickness": THICKNESS_BASE + THICKNESS_STEP * codes,
            "point": [f"p{i % N_POINTS}" for i in range(n)],
            "preimpulse": 1.0,
            "factory": "A",
        }
    )
    for channel_idx, channel in enumerate(CHANNEL_COLUMNS):
        curves = np.sin((codes[:, None] + 1) * t[None, :] + channel_idx)
        curves = curves + NOISE * rng.standard_normal((n, N_TIMEPOINTS))
        frame[channel] = list(curves)
    return frame


def write_level(root) -> None:
    rng = np.random.default_rng(SEED)
    level_dir = root / GLOBAL_CUT / DHI_KIND
    splits_dir = root / GLOBAL_CUT / SPLITS_KIND
    level_dir.mkdir(parents=True)
    splits_dir.mkdir(parents=True)
    for split in (TRAIN_LABEL, TEST_LABEL):
        frame = level_frame(split, rng)
        frame.to_parquet(level_dir / f"{split}.parquet", index=False)
        frame[[SAMPLE_ID_COLUMN]].to_parquet(
            splits_dir / f"manifest_{training_base.DHI_ID}_{split}.parquet", index=False
        )


def run_smoke(root, monkeypatch):
    exclusions = root / "exclusions.toml"
    exclusions.write_text(EXCLUSIONS, encoding="utf-8")
    monkeypatch.setenv("METADATA_EXCLUSIONS_FILE", str(exclusions))
    monkeypatch.setenv("DATA_DIR", str(root / "data"))
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeTrainableClassifier()
    )
    write_level(axis3_dir())
    out_dir = root / "out"
    run_base(
        TrainingBase(LEVEL_DHI),
        GLOBAL_CUT,
        SEED,
        out_dir,
        n_train_rows=None,
        n_jobs=1,
        fit_mode="fit_preprocessors",
        feature_space=base_features.FEATURE_SPACE_FULL,
    )
    return out_dir


def observed_metrics(out_dir) -> dict[str, float | int | None]:
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    numeric = extract_numeric_metrics(metrics)
    return {key: value for key, value in numeric.items() if key not in NONDETERMINISTIC_FIELDS}


@pytest.fixture
def smoke_dir(tmp_path, monkeypatch):
    return run_smoke(tmp_path, monkeypatch)


def test_metrics_json_matches_the_frozen_values(smoke_dir):
    observed = observed_metrics(smoke_dir)

    assert set(observed) == set(EXPECTED_METRICS)
    for key, expected in EXPECTED_METRICS.items():
        if expected is None:
            assert observed[key] is None
        else:
            assert observed[key] == pytest.approx(expected, rel=RTOL)


def test_predictions_match_the_frozen_values(smoke_dir):
    predictions = pd.read_parquet(smoke_dir / PREDICTIONS_FILE)
    proba_columns = [name for name in predictions.columns if name.startswith("proba_")]

    assert list(predictions.columns) == EXPECTED_PREDICTION_COLUMNS
    for name, expected in EXPECTED_PREDICTION_LABELS.items():
        assert predictions[name].tolist() == expected
    assert predictions[proba_columns].sum().tolist() == pytest.approx(EXPECTED_PROBA_SUMS, rel=RTOL)


def test_icl_context_matches_the_frozen_feature_space(smoke_dir):
    with np.load(smoke_dir / TABPFN_ICL_ARTIFACT_FILE, allow_pickle=True) as context:
        columns = context["columns"].tolist()
        column_sums = context["X"].astype(float).sum(axis=0).tolist()

    assert len(columns) == CATCH22_COLUMNS + len(META_FEATURES)
    assert columns[CATCH22_COLUMNS:] == META_FEATURES
    assert column_sums == pytest.approx(EXPECTED_CONTEXT_SUMS, rel=RTOL)
