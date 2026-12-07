from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axes.axis1_preprocessing.core import pipelines, point_reference, seed_runs
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN
from lib.io import read_json
from lib.splits.split_bundle import SPLIT_META_FILE, frozen_split_dir
from tests.unit.axis1_fakes import CLASS_NAMES, N_POINTS

REPO_ROOT = Path(__file__).resolve().parents[2]
N_CASES = 120
TRAIN_SIZE = 40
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


CHILD_RUN_SCRIPT = textwrap.dedent(
    """
    import sys
    from axes.axis1_preprocessing import run_axis1
    from axes.axis1_preprocessing.core import seed_runs
    from lib.splits import factory_data
    from tests.unit.axis1_fakes import small_estimator
    from tests.unit.test_axis1_run import TRAIN_SIZE, make_population

    factory_data.load_and_merge_datasets = make_population
    run_axis1.default_estimator = small_estimator
    run_axis1.configure_root = lambda **kwargs: None
    seed_runs.PREDICT_CHUNK_ROWS = 5
    run_axis1.NPZ_READ_BLOCK_ROWS = 7
    run_axis1.main(["--run-dir", sys.argv[1], "--train-size", str(TRAIN_SIZE)])
    """
)


def run_fresh_in_cwd(run_dir: Path, data_dir: Path, cwd: Path) -> None:
    env = os.environ.copy()
    env["DATA_DIR"] = str(data_dir)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"
    subprocess.run([sys.executable, "-c", CHILD_RUN_SCRIPT, str(run_dir)], cwd=cwd, env=env, check=True)


@pytest.fixture(scope="module")
def fresh(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("axis1")
    (root / "elsewhere").mkdir()
    fresh = root / "runs" / "n40"
    run_fresh_in_cwd(fresh, root / "data", root / "elsewhere")
    return fresh


@pytest.fixture(autouse=True)
def data_dir(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(fresh.parents[1] / "data"))


def test_cli_creates_the_frozen_split_and_writes_into_an_absolute_run_dir(fresh: Path) -> None:
    split_meta = read_json(frozen_split_dir() / SPLIT_META_FILE)
    assert split_meta["classes_raw"] == CLASS_NAMES
    assert split_meta["n_train"] + split_meta["n_test"] == N_CASES
    assert read_json(fresh / "pad_align" / "metrics.json")["train_size"] == TRAIN_SIZE
    for name in RESULT_JSONS:
        assert (fresh / name).exists(), name
    assert not list((fresh.parents[1] / "elsewhere").iterdir())
