from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes.axis1_preprocessing import run_axis1
from axes.axis1_preprocessing.core import pipelines, point_reference, seed_runs
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN
from lib.io import read_json
from lib.splits import factory_data
from lib.splits.split_bundle import SPLIT_META_FILE, frozen_split_dir, load_split_bundle
from tests.unit.axis1_fakes import CLASS_NAMES, N_POINTS, small_estimator

N_CASES = 120
TRAIN_SIZE = 40
TEST_ROWS_PER_POINT_AND_CLASS = 2
CHANNEL_LENGTH = 700
RESULT_JSONS = [
    "summary.json",
    "factorial_effects.json",
    *seed_runs.EFFECT_FILES.values(),
    point_reference.OUTPUT_FILE,
    *[f"{pipeline_id}/metrics.json" for pipeline_id in pipelines.PIPELINE_IDS],
]


def make_population() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = np.arange(N_CASES) % len(CLASS_NAMES)
    population = pd.DataFrame(
        {TARGET_COLUMN: np.array(CLASS_NAMES)[y], "point": [f"P{i % N_POINTS}" for i in range(N_CASES)]}
    )
    for column in CHANNEL_COLUMNS:
        values = rng.standard_normal((N_CASES, CHANNEL_LENGTH)) + y[:, None]
        population[column] = list(values.astype(np.float32))
    return population


@pytest.mark.filterwarnings("ignore:::matplotlib", "ignore:::upsetplot")
def test_cli_creates_the_frozen_split_and_writes_into_an_absolute_run_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    run_dir = tmp_path / "runs" / "n40"
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(factory_data, "load_and_merge_datasets", make_population)
    monkeypatch.setattr(run_axis1, "default_estimator", small_estimator)
    monkeypatch.setattr(run_axis1, "configure_root", lambda **kwargs: None)
    monkeypatch.setattr(seed_runs, "PREDICT_CHUNK_ROWS", 30)
    monkeypatch.setattr(run_axis1, "NPZ_READ_BLOCK_ROWS", 7)

    run_axis1.main(["--run-dir", str(run_dir), "--train-size", str(TRAIN_SIZE)])

    split_meta = read_json(frozen_split_dir() / SPLIT_META_FILE)
    assert split_meta["classes_raw"] == CLASS_NAMES
    assert split_meta["n_train"] + split_meta["n_test"] == N_CASES
    bundle = load_split_bundle(frozen_split_dir())
    assert set(Counter(zip(bundle.point_test, bundle.y_test)).values()) == {TEST_ROWS_PER_POINT_AND_CLASS}
    assert read_json(run_dir / "pad_align" / "metrics.json")["train_size"] == TRAIN_SIZE
    for name in RESULT_JSONS:
        assert (run_dir / name).exists(), name
    assert not list(elsewhere.iterdir())
