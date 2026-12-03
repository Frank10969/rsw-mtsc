from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from axes.axis1_preprocessing import run_axis1
from axes.axis1_preprocessing.core import pipelines, point_reference, seed_runs
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN
from lib.io import read_json
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TRAIN_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE
from models.minirocket.estimator import MiniRocketEstimator
from tests.unit.axis1_fakes import CLASS_NAMES, FEW_KERNELS, N_POINTS, small_estimator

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


@pytest.fixture(scope="module")
def foreign(fresh: Path) -> Path:
    foreign = fresh.parent / "foreign"
    shutil.copytree(fresh, foreign, ignore=shutil.ignore_patterns(run_axis1.MANIFEST_FILE))
    return foreign


def snapshot(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def expected_git_commit() -> str | None:
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return git.stdout.strip() if git.returncode == 0 else None


def test_cli_creates_the_frozen_split_and_writes_into_an_absolute_run_dir(fresh: Path) -> None:
    split_meta = read_json(frozen_split_dir() / SPLIT_META_FILE)
    assert split_meta["classes_raw"] == CLASS_NAMES
    assert split_meta["n_train"] + split_meta["n_test"] == N_CASES
    assert read_json(fresh / "pad_align" / "metrics.json")["train_size"] == TRAIN_SIZE
    for name in RESULT_JSONS:
        assert (fresh / name).exists(), name
    run = read_json(fresh / run_axis1.MANIFEST_FILE)["runs"][-1]
    assert run["git_commit"] == expected_git_commit()
    assert run["train_size"] == TRAIN_SIZE
    assert run["packages"]["numpy"]
    assert run["blas"]
    assert all(pool.keys() == {"internal_api", "version"} for pool in run["blas"])
    assert not {"host", "env_name", "git_branch", "run_dir"} & run.keys()
    assert not list((fresh.parents[1] / "elsewhere").iterdir())


@pytest.mark.parametrize("split_exists", [True, False], ids=["split_exists", "split_missing"])
def test_cli_creates_the_frozen_split_only_if_it_is_missing(
    split_exists: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not split_exists:
        monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    created: list[Path] = []
    monkeypatch.setattr(
        run_axis1, "get_or_create_split_bundle", lambda config, split_dir, seed: created.append(split_dir)
    )
    monkeypatch.setattr(run_axis1, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_axis1, "configure_root", lambda **kwargs: None)

    run_axis1.main(["--run-dir", str(tmp_path / "run"), "--train-size", str(TRAIN_SIZE)])

    assert created == ([] if split_exists else [frozen_split_dir()])


def test_refuses_a_run_folder_with_results_of_another_run(foreign: Path) -> None:
    before = snapshot(foreign)

    with pytest.raises(FileExistsError, match="pad_align"):
        run_axis1.run(foreign, TRAIN_SIZE, estimator_factory=small_estimator)

    assert snapshot(foreign) == before


def test_restart_after_a_crash_behind_summary_rebuilds_the_run_files_without_fitting(
    fresh: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crashed = fresh.parent / "n40_crash_after_summary"

    def crash(run_dir: Path) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(run_axis1, "write_factorial_effects", crash)
        with pytest.raises(KeyboardInterrupt):
            run_axis1.run(crashed, TRAIN_SIZE, estimator_factory=small_estimator)
    assert (crashed / "summary.json").exists()
    assert not (crashed / point_reference.OUTPUT_FILE).exists()
    fitted: list[int] = []

    def counting_estimator(seed: int) -> MiniRocketEstimator:
        fitted.append(seed)
        return small_estimator(seed)

    run_axis1.run(crashed, TRAIN_SIZE, estimator_factory=counting_estimator)

    assert fitted == []
    for name in RESULT_JSONS:
        assert read_json(crashed / name) == read_json(fresh / name), name


def test_cli_leaves_a_foreign_run_folder_untouched(foreign: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def configure_root(log_file: Path) -> None:
        log_file.touch()

    monkeypatch.setattr(run_axis1, "configure_root", configure_root)
    before = snapshot(foreign)

    with pytest.raises(FileExistsError):
        run_axis1.main(["--run-dir", str(foreign), "--train-size", str(TRAIN_SIZE)])

    assert snapshot(foreign) == before


def test_refuses_a_stored_subsample_of_another_size(fresh: Path) -> None:
    other = fresh.parent / "n40_other_size"
    other.mkdir()
    (other / SUBSAMPLE_FILE).write_bytes((fresh / SUBSAMPLE_FILE).read_bytes())

    with pytest.raises(ValueError, match="40"):
        run_axis1.run(other, TRAIN_SIZE // 2, estimator_factory=small_estimator)

    assert not (other / "pad_align").exists()


def test_reading_rows_beyond_the_member_fails() -> None:
    train_path = frozen_split_dir() / SPLIT_TRAIN_FILE
    with np.load(train_path) as archive:
        y = archive["y"]
    rows = np.array([0, 5, len(y) - 1])

    assert run_axis1.read_npz_rows(train_path, "y", rows).tolist() == y[rows].tolist()
    with pytest.raises(ValueError, match="rows"):
        run_axis1.read_npz_rows(train_path, "y", np.array([0, len(y)]))


def test_refuses_to_continue_with_other_seeds_than_the_finished_pipelines(fresh: Path) -> None:
    probe = fresh.parent / "n40_probe_then_full"
    run_axis1.run(probe, TRAIN_SIZE, pipelines=["pad_align"], seeds=[42], estimator_factory=small_estimator)
    before = snapshot(probe)

    with pytest.raises(FileExistsError, match="pad_align"):
        run_axis1.run(probe, TRAIN_SIZE, estimator_factory=small_estimator)

    assert snapshot(probe) == before


def test_restart_after_a_crash_skips_finished_pipelines_and_matches_an_uninterrupted_run(fresh: Path) -> None:
    resumed = fresh.parent / "n40_resumed"
    n_seeds = len(pipelines.MINIROCKET_SEEDS)
    finished, pending = pipelines.PIPELINE_IDS[:3], pipelines.PIPELINE_IDS[3:]
    fitted: list[int] = []

    def crash_in_fourth_pipeline(seed: int) -> MiniRocketEstimator:
        if len(fitted) == len(finished) * n_seeds:
            raise KeyboardInterrupt
        fitted.append(seed)
        return small_estimator(seed)

    with pytest.raises(KeyboardInterrupt):
        run_axis1.run(resumed, TRAIN_SIZE, estimator_factory=crash_in_fourth_pipeline)

    for pipeline_id in finished:
        assert read_json(resumed / pipeline_id / "metrics.json") == read_json(fresh / pipeline_id / "metrics.json")
    assert not (resumed / pending[0] / "metrics.json").exists()
    for name in ("summary.json", "factorial_effects.json", point_reference.OUTPUT_FILE):
        assert not (resumed / name).exists()
    subsample_written = (resumed / SUBSAMPLE_FILE).stat().st_mtime_ns

    refitted: list[int] = []

    def counting_estimator(seed: int) -> MiniRocketEstimator:
        refitted.append(seed)
        return small_estimator(seed)

    run_axis1.run(resumed, TRAIN_SIZE, estimator_factory=counting_estimator)

    assert len(refitted) == len(pending) * n_seeds
    assert (resumed / SUBSAMPLE_FILE).stat().st_mtime_ns == subsample_written
    for name in RESULT_JSONS:
        assert read_json(resumed / name) == read_json(fresh / name), name
    for pipeline_id in pipelines.PIPELINE_IDS:
        with (
            np.load(resumed / pipeline_id / seed_runs.PREDICTIONS_FILE) as a,
            np.load(fresh / pipeline_id / seed_runs.PREDICTIONS_FILE) as b,
        ):
            for member in b.files:
                np.testing.assert_array_equal(a[member], b[member])
    manifest = read_json(resumed / run_axis1.MANIFEST_FILE)
    assert [run["status"] for run in manifest["runs"]] == ["failed", "completed"]
    assert all(run["git_commit"] == expected_git_commit() for run in manifest["runs"])
    assert {pipeline_id: entry["status"] for pipeline_id, entry in manifest["pipelines"].items()} == dict.fromkeys(
        pipelines.PIPELINE_IDS, "done"
    )


def test_probe_writes_pipeline_files_only_and_predicts_from_disk(
    fresh: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spill_root = tmp_path / "spill"
    spill_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(spill_root))
    predict_inputs: list[type] = []
    spill_dirs: list[str] = []

    class SpyEstimator(MiniRocketEstimator):
        def predict_proba(self, X: Any) -> Any:
            predict_inputs.append(type(X))
            spill_dirs.append(Path(X.filename).parent.name)
            return super().predict_proba(X)

    probe = fresh.parent / "n40_probe"
    seed = pipelines.MINIROCKET_SEEDS[0]
    run_axis1.run(
        probe,
        TRAIN_SIZE,
        pipelines=["pad_point_z"],
        seeds=[seed],
        estimator_factory=lambda s: SpyEstimator(n_kernels=FEW_KERNELS, random_state=s, n_jobs=1),
    )

    metrics = read_json(probe / "pad_point_z" / "metrics.json")
    assert metrics["seeds"] == [seed]
    reference_seed = read_json(fresh / "pad_point_z" / "metrics.json")["per_seed"][0]
    assert metrics["per_seed"] == [reference_seed]
    assert (probe / "pad_point_z" / seed_runs.PREDICTIONS_FILE).exists()
    for name in ("summary.json", "factorial_effects.json", point_reference.OUTPUT_FILE):
        assert not (probe / name).exists()
    assert not (probe / "pad_align").exists()
    manifest = read_json(probe / run_axis1.MANIFEST_FILE)
    assert manifest["runs"][-1]["status"] == "completed"
    seed_entry = manifest["pipelines"]["pad_point_z"]["seeds"][str(seed)]
    assert seed_entry["runtime_s"] >= seed_entry["fit_s"] >= 0
    assert seed_entry["peak_rss_mb"] > 0
    assert predict_inputs == [np.memmap]
    assert spill_dirs[0].startswith("axis1_run_")
    assert not list(spill_root.iterdir())
