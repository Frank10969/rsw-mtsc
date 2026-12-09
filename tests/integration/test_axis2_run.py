from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from axes.axis2_architecture_scaling import run_axis2, run_summary
from axes.axis2_architecture_scaling.export_figure_data import read_cells
from axes.axis2_architecture_scaling.run_axis2 import LaunchResult, LaunchSpec, run_scaling_experiment

SPEC = LaunchSpec(kind="native", argv_prefix=("python", "-m", "cell_module"))
SEED = 7
TIMEOUT_S = 5
SIZES = (100, 200)
METRICS_CONTENT = {
    "test_balanced_accuracy": 0.5,
    "test_f1_macro": 0.25,
    "test_mcc": 0.125,
    "posthoc_test_balanced_accuracy": 0.75,
    "peak_ram_mb": 2048.0,
    "peak_vram_mb": 512.0,
    "class_names": ["OK", "Critical Error"],
    "confusion_matrix": [[3, 1], [1, 3]],
    "train_confusion_matrix": [[4, 0], [0, 4]],
}
CSV_HEADER = ["model", "train_size", "status", "error_type", "timestamp_start", "timestamp_end", "duration_s"]


DRAW_PLOTS = run_summary.write_aggregate_plots


@pytest.fixture(autouse=True)
def no_memory_wait_and_plots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_axis2, "wait_for_free_memory", lambda: None)
    monkeypatch.setattr(run_summary, "write_aggregate_plots", lambda *args, **kwargs: None)


class FakeLauncher:
    def __init__(self, outcomes: dict[tuple[str, int], LaunchResult | Exception]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[LaunchSpec, list[str], Path, float]] = []

    def __call__(self, spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
        self.calls.append((spec, cmd, log_path, timeout_s))
        model, size = cmd[cmd.index("--model") + 1], int(cmd[cmd.index("--train-size") + 1])
        outcome = self.outcomes[(model, size)]
        if isinstance(outcome, Exception):
            raise outcome
        if outcome.returncode == 0 and not outcome.timed_out:
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "metrics.json").write_text(json.dumps(METRICS_CONTENT), encoding="utf-8")
        return outcome


def mixed_outcomes() -> dict[tuple[str, int], LaunchResult | Exception]:
    return {
        ("minirocket", 100): LaunchResult(0, False),
        ("fcnn", 100): LaunchResult(1, False),
        ("minirocket", 200): LaunchResult(0, False),
        ("fcnn", 200): LaunchResult(137, False),
    }


def run_grid(root: Path, launcher: FakeLauncher, models: tuple[str, ...] = ("minirocket", "fcnn")) -> list[Any]:
    return run_scaling_experiment(
        models=models,
        train_sizes=SIZES,
        run_dir=root,
        seed=SEED,
        timeout_s=TIMEOUT_S,
        launch=launcher,
        launch_specs=dict.fromkeys(models, SPEC),
    )


@pytest.fixture
def finished_run(tmp_path: Path) -> tuple[Path, FakeLauncher, list[Any]]:
    root = tmp_path / "run"
    launcher = FakeLauncher(mixed_outcomes())
    return root, launcher, run_grid(root, launcher)


def test_cells_run_by_ascending_size_with_their_command_line(
    finished_run: tuple[Path, FakeLauncher, list[Any]],
) -> None:
    root, launcher, _ = finished_run

    assert [
        (call[1][call[1].index("--model") + 1], call[1][call[1].index("--train-size") + 1]) for call in launcher.calls
    ] == [
        ("minirocket", "100"),
        ("fcnn", "100"),
        ("minirocket", "200"),
        ("fcnn", "200"),
    ]
    spec, cmd, log_path, timeout_s = launcher.calls[1]
    assert spec == SPEC
    assert cmd == [
        "python",
        "-m",
        "cell_module",
        "--model",
        "fcnn",
        "--train-size",
        "100",
        "--out-dir",
        str(root / "n100" / "fcnn"),
        "--seed",
        str(SEED),
    ]
    assert log_path == root / "n100" / "fcnn" / "training.log"
    assert timeout_s == TIMEOUT_S + run_axis2.POSTHOC_GRACE_S


def test_cell_outcomes_are_classified_and_persisted(finished_run: tuple[Path, FakeLauncher, list[Any]]) -> None:
    root, _, records = finished_run

    assert [(r.model, r.train_size, r.status, r.error_type) for r in records] == [
        ("minirocket", 100, "ok", None),
        ("fcnn", 100, "error", "exit_1"),
        ("minirocket", 200, "ok", None),
        ("fcnn", 200, "oom", "sigkill_137"),
    ]
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    assert list(status) == ["minirocket@100", "fcnn@100", "minirocket@200", "fcnn@200"]
    assert status["fcnn@200"]["status"] == "oom"
    assert status["minirocket@100"]["error_type"] is None
    with (root / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == CSV_HEADER
    assert [(row["model"], row["train_size"], row["status"]) for row in rows] == [
        ("minirocket", "100", "ok"),
        ("fcnn", "100", "error"),
        ("minirocket", "200", "ok"),
        ("fcnn", "200", "oom"),
    ]


def test_second_run_skips_ok_cells_and_reruns_the_others(finished_run: tuple[Path, FakeLauncher, list[Any]]) -> None:
    root, _, _ = finished_run
    outcomes = mixed_outcomes()
    outcomes[("fcnn", 100)] = LaunchResult(0, False)
    launcher = FakeLauncher(outcomes)

    records = run_grid(root, launcher)

    assert [
        (call[1][call[1].index("--model") + 1], call[1][call[1].index("--train-size") + 1]) for call in launcher.calls
    ] == [
        ("fcnn", "100"),
        ("fcnn", "200"),
    ]
    assert [(r.model, r.train_size, r.status) for r in records] == [
        ("minirocket", 100, "ok"),
        ("fcnn", 100, "ok"),
        ("minirocket", 200, "ok"),
        ("fcnn", 200, "oom"),
    ]


@pytest.mark.parametrize(
    ("result", "with_metrics", "status", "error_type"),
    [
        (LaunchResult(0, True), False, "timeout", "timeout"),
        (LaunchResult(0, True), True, "ok", "posthoc_timeout"),
        (LaunchResult(-9, False), False, "oom", "sigkill_-9"),
        (LaunchResult(0, False), False, "error", "no_metrics"),
    ],
)
def test_launch_results_map_to_status_and_error_type(
    tmp_path: Path, result: LaunchResult, with_metrics: bool, status: str, error_type: str
) -> None:
    root = tmp_path / "run"
    cell_dir = root / "n100" / "minirocket"

    class Launcher(FakeLauncher):
        def __call__(self, spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
            if with_metrics:
                cell_dir.mkdir(parents=True, exist_ok=True)
                (cell_dir / "metrics.json").write_text(json.dumps(METRICS_CONTENT), encoding="utf-8")
            return result

    records = run_scaling_experiment(
        models=("minirocket",),
        train_sizes=(100,),
        run_dir=root,
        launch=Launcher({}),
        launch_specs={"minirocket": SPEC},
    )

    assert [(r.status, r.error_type) for r in records] == [(status, error_type)]


@pytest.mark.parametrize(
    ("launch_specs", "error_type"),
    [({"minirocket": SPEC}, "launch_failed_RuntimeError"), ({}, "launch_failed_KeyError")],
)
def test_a_failing_launch_is_recorded_as_an_error_cell(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, launch_specs: dict[str, LaunchSpec], error_type: str
) -> None:
    launcher = FakeLauncher({("minirocket", 100): RuntimeError("no docker")})

    with caplog.at_level(logging.WARNING, logger="axes.axis2_architecture_scaling.run_axis2"):
        records = run_scaling_experiment(
            models=("minirocket",),
            train_sizes=(100,),
            run_dir=tmp_path / "run",
            launch=launcher,
            launch_specs=launch_specs,
        )

    assert [(r.status, r.error_type) for r in records] == [("error", error_type)]
    assert any(message.startswith("cell minirocket@100: launch failed (") for message in caplog.messages)


def test_a_stale_metrics_file_is_removed_before_the_cell_runs(tmp_path: Path) -> None:
    root = tmp_path / "run"
    stale = root / "n100" / "minirocket" / "metrics.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")
    (root / "run_status.json").write_text(
        json.dumps(
            {
                "minirocket@100": {
                    "model": "minirocket",
                    "train_size": 100,
                    "status": "error",
                    "error_type": "exit_1",
                    "timestamp_start": "a",
                    "timestamp_end": "b",
                    "duration_s": 1.0,
                }
            }
        ),
        encoding="utf-8",
    )
    seen: list[bool] = []

    def launch(spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
        seen.append(stale.exists())
        return LaunchResult(0, False)

    records = run_scaling_experiment(
        models=("minirocket",), train_sizes=(100,), run_dir=root, launch=launch, launch_specs={"minirocket": SPEC}
    )

    assert seen == [False]
    assert [(r.status, r.error_type) for r in records] == [("error", "no_metrics")]


@pytest.fixture
def plotted_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(run_summary, "write_aggregate_plots", DRAW_PLOTS)
    root = tmp_path / "plotted"
    run_grid(root, FakeLauncher(mixed_outcomes()))
    return root


def test_interim_summary_tables_follow_the_cell_outcomes(plotted_run: Path) -> None:
    root = plotted_run

    table = pd.read_csv(root / "summary.csv")
    long_table = pd.read_csv(root / "summary_long.csv")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))

    assert list(table.columns[:33]) == [
        "model",
        "train_size",
        "status",
        "error_type",
        "test_f1_macro",
        "test_balanced_accuracy",
        "test_worst_class_recall",
        "test_n_predicted_classes",
        "test_mcc",
        "generalization_gap_balanced_accuracy",
        "generalization_gap_mcc",
        "test_f1_weighted",
        "generalization_gap_f1_macro",
        "test_accuracy",
        "test_roc_auc_macro",
        "train_time_s",
        "predict_time_s",
        "peak_ram_mb",
        "peak_vram_mb",
        "peak_vram_reserved_mb",
        "posthoc_test_balanced_accuracy",
        "posthoc_test_f1_macro",
        "posthoc_test_f1_weighted",
        "posthoc_test_mcc",
        "posthoc_time_s",
        "posthoc_error",
        "generalization_gap_posthoc_balanced_accuracy",
        "generalization_gap_posthoc_f1_macro",
        "generalization_gap_posthoc_mcc",
        "effective_balanced_accuracy",
        "effective_f1_macro",
        "effective_mcc",
        "effective_mechanism",
    ]
    assert list(table.columns[-3:]) == ["peak_ram_mb_text", "peak_vram_mb_text", "peak_vram_reserved_mb_text"]
    memory_names = ["peak_ram_mb", "peak_vram_mb", "peak_vram_reserved_mb"]
    columns = list(table.columns)
    positions = [columns.index(name) for name in memory_names]
    assert positions == list(range(positions[0], positions[0] + 3))
    assert list(zip(table["model"], table["train_size"], table["status"], strict=True)) == [
        ("fcnn", 100, "error"),
        ("minirocket", 100, "ok"),
        ("fcnn", 200, "oom"),
        ("minirocket", 200, "ok"),
    ]
    ok_rows = table[table["status"] == "ok"]
    assert list(ok_rows["test_balanced_accuracy"]) == [0.5, 0.5]
    assert list(ok_rows["effective_balanced_accuracy"]) == [0.75, 0.75]
    assert list(ok_rows["peak_ram_mb_text"]) == [f"{METRICS_CONTENT['peak_ram_mb'] / 1024:.1f} GB"] * 2
    assert list(ok_rows["peak_vram_mb_text"]) == ["512 MB", "512 MB"]
    assert table[table["status"] != "ok"]["test_balanced_accuracy"].isna().all()
    assert list(long_table.columns) == ["model", "train_size", "status", "metric", "value"]
    assert {"confusion_true_OK_pred_Critical Error", "test_balanced_accuracy"} <= set(long_table["metric"])
    assert summary["n_cells"] == 4
    assert summary["status_counts"] == {"ok": 2, "error": 1, "oom": 1}
    assert summary["best_model_by_size"] == {"100": "minirocket", "200": "minirocket"}
    assert sorted(path.name for path in (root / "plots").iterdir() if path.suffix == ".png") == [
        "class_recall_matrix.png",
        "comparison_f1_mcc_effective_n100.png",
        "comparison_f1_mcc_effective_n200.png",
        "comparison_f1_mcc_generalization_gap_n100.png",
        "comparison_f1_mcc_generalization_gap_n200.png",
        "dual_heatmap_raw_vs_effective.png",
    ]


def test_figure_data_reads_the_summary_and_lets_probe_cells_replace_main_cells(
    finished_run: tuple[Path, FakeLauncher, list[Any]], tmp_path: Path
) -> None:
    root, _, _ = finished_run
    probe_root = tmp_path / "probe"
    probe_launcher = FakeLauncher({("fcnn", 200): LaunchResult(0, False)})
    run_scaling_experiment(
        models=("fcnn",),
        train_sizes=(200,),
        run_dir=probe_root,
        seed=SEED,
        launch=probe_launcher,
        launch_specs={"fcnn": SPEC},
    )

    main_only = read_cells(root, None)
    combined = read_cells(root, probe_root)

    assert list(main_only["probe"]) == [False] * 4
    assert set(main_only["run_dir"]) == {str(root)}
    assert list(main_only["run_model"]) == list(main_only["model"])
    row = combined[(combined["model"] == "fcnn") & (combined["train_size"] == 200)].iloc[0]
    assert (row["status"], row["probe"], row["run_dir"]) == ("ok", True, str(probe_root))
    assert len(combined) == 4
    assert combined[combined["probe"]].shape[0] == 1
