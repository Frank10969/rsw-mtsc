from __future__ import annotations

import contextlib
import csv
import inspect
import json
import subprocess
import sys
from dataclasses import dataclass

import pytest

from axes.axis2_architecture_scaling import run_axis2
from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE, RUN_STATUS_FILE, cell_name, cell_out_dir
from axes.axis2_architecture_scaling.run_axis2 import (
    CELL_MODULE,
    CSV_FIELDS,
    DOCKER_DATA_MOUNT,
    DOCKER_IMAGE,
    DOCKER_REPO_MOUNT,
    DOCKER_RESULTS_MOUNT,
    DOCKER_SPEC,
    LAUNCH_SPECS,
    NATIVE_SPEC,
    POSTHOC_GRACE_S,
    RESULTS_CSV_FILE,
    LaunchResult,
    build_plan,
    compose_command,
    docker_container_name,
    repo_root,
    run_scaling_experiment,
)
from lib import paths

SEED = 42

REAL_WAIT_FOR_FREE_MEMORY = run_axis2.wait_for_free_memory
REAL_SUMMARIZE_AFTER_SIZE_ROW = run_axis2.summarize_after_size_row


@pytest.fixture(autouse=True)
def data_and_results_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))


@pytest.fixture(autouse=True)
def no_interim_summary(monkeypatch):
    monkeypatch.setattr(run_axis2, "summarize_after_size_row", lambda root, size: None)


@pytest.fixture(autouse=True)
def never_wait_for_real_memory(monkeypatch):
    monkeypatch.setattr(run_axis2, "wait_for_free_memory", lambda: None)


@dataclass
class FakeOutcome:
    returncode: int = 0
    timed_out: bool = False
    write_metrics: bool = False
    log_text: str = ""


class RecordingLauncher:
    def __init__(self, outcomes: dict[tuple[str, int], FakeOutcome]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[str, int]] = []

    def __call__(self, spec, cmd, log_path, timeout_s) -> LaunchResult:
        key = cell_key(cmd)
        self.calls.append(key)
        outcome = self.outcomes[key]
        if outcome.log_text:
            log_path.write_text(outcome.log_text, encoding="utf-8")
        if outcome.write_metrics:
            (log_path.parent / METRICS_FILE).write_text("{}", encoding="utf-8")
        return LaunchResult(returncode=outcome.returncode, timed_out=outcome.timed_out)


def cell_key(cmd: list[str]) -> tuple[str, int]:
    return cmd[cmd.index("--model") + 1], int(cmd[cmd.index("--train-size") + 1])


def boom_launcher(spec, cmd, log_path, timeout_s):
    raise AssertionError("launcher must not be called for a completed cell")


def run_single(tmp_path, outcome: FakeOutcome, model: str = "minirocket", size: int = 1000):
    launcher = RecordingLauncher({(model, size): outcome})
    records = run_scaling_experiment(
        models=[model], train_sizes=[size], run_dir=tmp_path, seed=SEED, timeout_s=123, launch=launcher
    )
    return records[0], launcher


def test_plan_orders_sizes_ascending_deterministic():
    plan = build_plan(["beta", "alpha"], [100, 10])
    assert plan == [("beta", 10), ("alpha", 10), ("beta", 100), ("alpha", 100)]


def test_compose_command_native_has_all_flags(tmp_path):
    out_dir = tmp_path / "n1000" / "minirocket"
    cmd = compose_command(NATIVE_SPEC, "minirocket", 1000, out_dir, SEED)
    assert cmd[:3] == [sys.executable, "-m", CELL_MODULE]
    assert cmd[cmd.index("--model") + 1] == "minirocket"
    assert cmd[cmd.index("--train-size") + 1] == "1000"
    assert cmd[cmd.index("--out-dir") + 1] == str(out_dir)
    assert cmd[cmd.index("--seed") + 1] == str(SEED)


def test_compose_command_docker_has_image_mounts_env_workdir_and_name():
    out_dir = paths.results_dir() / "axes" / "axis2" / "_unit_test" / "n1000" / "litemv"
    cmd = compose_command(DOCKER_SPEC, "litemv", 1000, out_dir, SEED)

    assert cmd[:3] == ["docker", "run", "--rm"]
    assert cmd[cmd.index("--gpus") + 1] == "all"
    assert cmd[cmd.index("--name") + 1] == "axis2_litemv_1000"
    assert "--ipc=host" in cmd
    assert cmd.count("--ulimit") == 2
    assert any(arg.startswith("--shm-size=") for arg in cmd)
    assert f"DATA_DIR={DOCKER_DATA_MOUNT}" in cmd
    assert f"RESULTS_DIR={DOCKER_RESULTS_MOUNT}" in cmd
    assert f"PYTHONPATH={DOCKER_REPO_MOUNT}/src" in cmd
    assert f"{repo_root()}:{DOCKER_REPO_MOUNT}" in cmd
    assert f"{paths.data_dir().resolve()}:{DOCKER_DATA_MOUNT}" in cmd
    assert f"{paths.results_dir().resolve()}:{DOCKER_RESULTS_MOUNT}" in cmd
    assert cmd[cmd.index("-w") + 1] == DOCKER_REPO_MOUNT
    assert DOCKER_IMAGE in cmd
    assert cmd[cmd.index(DOCKER_IMAGE) + 1 : cmd.index(DOCKER_IMAGE) + 3] == ["python3", "-m"]
    assert CELL_MODULE in cmd
    assert cmd[cmd.index("--model") + 1] == "litemv"
    assert cmd[cmd.index("--train-size") + 1] == "1000"
    assert cmd[cmd.index("--seed") + 1] == str(SEED)


def test_compose_command_docker_out_dir_is_relative_to_results_dir():
    out_dir = paths.results_dir() / "axes" / "axis2" / "_unit_test" / "n1000" / "fcnn"
    cmd = compose_command(DOCKER_SPEC, "fcnn", 1000, out_dir, SEED)

    out_dir_arg = cmd[cmd.index("--out-dir") + 1]
    assert out_dir_arg == f"{DOCKER_RESULTS_MOUNT}/axes/axis2/_unit_test/n1000/fcnn"


def test_compose_command_docker_container_name_is_unique_per_cell():
    small = compose_command(DOCKER_SPEC, "litemv", 1000, paths.results_dir() / "n1000" / "litemv", SEED)
    large = compose_command(DOCKER_SPEC, "litemv", 100_000, paths.results_dir() / "n100000" / "litemv", SEED)
    assert small[small.index("--name") + 1] != large[large.index("--name") + 1]
    assert docker_container_name("litemv", 1000) == "axis2_litemv_1000"


def test_docker_launch_timeout_kills_named_container_not_client(tmp_path, monkeypatch):
    killed: list[str] = []
    monkeypatch.setattr(run_axis2, "docker_kill", lambda container: killed.append(container))
    monkeypatch.setattr(run_axis2, "docker_remove", lambda container: None)

    class FakeDockerProcess:
        def __init__(self, *args, **kwargs) -> None:
            self.returncode = None
            self.calls = 0

        def wait(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout)
            self.returncode = -9
            return self.returncode

    monkeypatch.setattr(run_axis2.subprocess, "Popen", lambda *a, **k: FakeDockerProcess())

    out_dir = paths.results_dir() / "axes" / "axis2" / "_unit_test" / "n1000" / "litemv"
    cmd = compose_command(DOCKER_SPEC, "litemv", 1000, out_dir, SEED)
    result = run_axis2.docker_launch(DOCKER_SPEC, cmd, tmp_path / "training.log", timeout_s=1)

    assert result.timed_out is True
    assert killed == ["axis2_litemv_1000"]


class StubbornClient:
    def __init__(self, exits_on_wait: int | None) -> None:
        self.exits_on_wait = exits_on_wait
        self.waits = 0
        self.killed = False

    def wait(self, timeout=None):
        self.waits += 1
        if self.exits_on_wait is None or self.waits < self.exits_on_wait:
            raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout)
        return -9

    def kill(self) -> None:
        self.killed = True


@pytest.mark.parametrize(
    ("exits_on_wait", "expected_code", "expected_kill"),
    [(1, -9, False), (2, -9, True), (None, -run_axis2.SIGKILL_SIGNAL, True)],
)
def test_stop_docker_client_escalates_until_the_client_exits(monkeypatch, exits_on_wait, expected_code, expected_kill):
    killed: list[str] = []
    monkeypatch.setattr(run_axis2, "docker_kill", lambda container: killed.append(container))
    client = StubbornClient(exits_on_wait)

    code = run_axis2.stop_docker_client(client, "axis2_litemv_1000")

    assert code == expected_code
    assert client.killed is expected_kill
    assert killed == ["axis2_litemv_1000"]


def test_default_launch_dispatches_docker_and_native_by_kind(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(run_axis2, "docker_launch", lambda *a: calls.append("docker"))
    monkeypatch.setattr(run_axis2, "native_launch", lambda *a: calls.append("native"))

    run_axis2.default_launch(DOCKER_SPEC, [], repo_root(), 1)
    run_axis2.default_launch(NATIVE_SPEC, [], repo_root(), 1)

    assert calls == ["docker", "native"]


def test_status_ok_when_exit_zero_and_metrics_present(tmp_path):
    record, _ = run_single(tmp_path, FakeOutcome(returncode=0, write_metrics=True))
    assert record.status == "ok"
    assert record.error_type is None


def test_status_error_when_exit_zero_but_no_metrics(tmp_path):
    record, _ = run_single(tmp_path, FakeOutcome(returncode=0, write_metrics=False))
    assert record.status == "error"
    assert record.error_type == "no_metrics"


def test_status_timeout_when_killed_by_run_axis2(tmp_path):
    record, _ = run_single(tmp_path, FakeOutcome(returncode=-9, timed_out=True))
    assert record.status == "timeout"
    assert record.error_type == "timeout"


def test_status_ok_posthoc_timeout_when_killed_but_metrics_present(tmp_path):
    record, _ = run_single(tmp_path, FakeOutcome(returncode=-9, timed_out=True, write_metrics=True))
    assert record.status == "ok"
    assert record.error_type == "posthoc_timeout"


def test_status_oom_when_exit_137_without_timeout(tmp_path):
    record, _ = run_single(tmp_path, FakeOutcome(returncode=137, timed_out=False))
    assert record.status == "oom"


def test_status_oom_when_cuda_marker_in_log(tmp_path):
    record, _ = run_single(tmp_path, FakeOutcome(returncode=1, log_text="epoch 3\nRuntimeError: CUDA out of memory\n"))
    assert record.status == "oom"


def test_status_error_when_nonzero_exit_without_marker(tmp_path):
    record, _ = run_single(tmp_path, FakeOutcome(returncode=1, log_text="traceback: ValueError\n"))
    assert record.status == "error"
    assert record.error_type == "exit_1"


def test_loop_continues_after_a_failure(tmp_path):
    outcomes = {
        ("minirocket", 10): FakeOutcome(returncode=1, log_text="ValueError\n"),
        ("minirocket", 100): FakeOutcome(returncode=0, write_metrics=True),
    }
    launcher = RecordingLauncher(outcomes)
    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[10, 100], run_dir=tmp_path, seed=SEED, launch=launcher
    )
    assert launcher.calls == [("minirocket", 10), ("minirocket", 100)]
    by_size = {r.train_size: r.status for r in records}
    assert by_size == {10: "error", 100: "ok"}


def test_skip_completed_does_not_call_launcher(tmp_path):
    out_dir = cell_out_dir(tmp_path, "minirocket", 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=boom_launcher
    )
    assert records[0].status == "ok"


def test_launch_receives_timeout_plus_posthoc_grace_as_kill_time(tmp_path):
    captured: list[float] = []

    def capturing_launch(spec, cmd, log_path, timeout_s):
        captured.append(timeout_s)
        return LaunchResult(returncode=0, timed_out=False)

    run_scaling_experiment(
        models=["minirocket"],
        train_sizes=[1000],
        run_dir=tmp_path,
        seed=SEED,
        timeout_s=123,
        launch=capturing_launch,
    )
    assert captured == [123 + POSTHOC_GRACE_S]


def test_posthoc_timeout_cell_is_skipped_on_resume(tmp_path):
    run_single(tmp_path, FakeOutcome(returncode=-9, timed_out=True, write_metrics=True))
    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=boom_launcher
    )
    assert records[0].status == "ok"
    assert records[0].error_type == "posthoc_timeout"


def test_results_csv_and_run_status_have_full_schema(tmp_path):
    run_single(tmp_path, FakeOutcome(returncode=0, write_metrics=True))

    with (tmp_path / RESULTS_CSV_FILE).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert set(rows[0]) == set(CSV_FIELDS)
    assert rows[0]["model"] == "minirocket"
    assert rows[0]["train_size"] == "1000"
    assert rows[0]["status"] == "ok"

    status = json.loads((tmp_path / RUN_STATUS_FILE).read_text(encoding="utf-8"))
    entry = status[cell_name("minirocket", 1000)]
    assert set(entry) == set(CSV_FIELDS)
    assert entry["status"] == "ok"
    assert entry["train_size"] == 1000


def test_launch_specs_run_tabpfn_icl_natively():
    assert LAUNCH_SPECS["tabpfn_icl"] is NATIVE_SPEC
    assert LAUNCH_SPECS["tabpfn_icl"].argv_prefix[0] == sys.executable


def test_rerun_overwrites_row_instead_of_duplicating(tmp_path):
    run_single(tmp_path, FakeOutcome(returncode=1, log_text="ValueError\n"))
    run_single(tmp_path, FakeOutcome(returncode=0, write_metrics=True))

    with (tmp_path / RESULTS_CSV_FILE).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"

    status = json.loads((tmp_path / RUN_STATUS_FILE).read_text(encoding="utf-8"))
    assert status[cell_name("minirocket", 1000)]["status"] == "ok"


def test_classify_treats_negative_sigkill_returncode_as_oom(tmp_path):
    result = run_axis2.LaunchResult(returncode=-9, timed_out=False)
    status, error_type = run_axis2.classify(result, tmp_path, "")
    assert status == "oom"
    assert "sigkill" in error_type


TF_BENIGN_ALLOCATOR_WARNING = (
    "Epoch 1500/1500 done\n"
    "W tensorflow/core/common_runtime/bfc_allocator.cc:479] Allocator (GPU_0_bfc) ran out of memory "
    "trying to allocate 2.00GiB with freed_by_count=0. The caller indicates that this is not a "
    "failure, but this may mean that there could be performance gains if more memory were available.\n"
)


def test_clean_exit_with_metrics_beats_benign_oom_marker(tmp_path):
    record, _ = run_single(
        tmp_path, FakeOutcome(returncode=0, write_metrics=True, log_text=TF_BENIGN_ALLOCATOR_WARNING)
    )
    assert record.status == "ok"
    assert record.error_type is None


def test_oom_marker_still_wins_without_metrics(tmp_path):
    record, _ = run_single(tmp_path, FakeOutcome(returncode=0, log_text=TF_BENIGN_ALLOCATOR_WARNING))
    assert record.status == "oom"


def test_failed_cell_with_metrics_is_rerun_on_resume(tmp_path):
    run_single(tmp_path, FakeOutcome(returncode=137, write_metrics=True))
    launcher = RecordingLauncher({("minirocket", 1000): FakeOutcome(returncode=0, write_metrics=True)})
    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=launcher
    )
    assert launcher.calls == [("minirocket", 1000)]
    assert records[0].status == "ok"


def test_ok_cell_with_metrics_is_skipped_on_resume(tmp_path):
    run_single(tmp_path, FakeOutcome(returncode=0, write_metrics=True))
    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=boom_launcher
    )
    assert records[0].status == "ok"


def test_unknown_model_is_recorded_and_loop_continues(tmp_path):
    launcher = RecordingLauncher({("minirocket", 1000): FakeOutcome(returncode=0, write_metrics=True)})
    records = run_scaling_experiment(
        models=["nosuchmodel", "minirocket"],
        train_sizes=[1000],
        run_dir=tmp_path,
        seed=SEED,
        launch=launcher,
    )
    by_model = {r.model: r for r in records}
    assert by_model["nosuchmodel"].status == "error"
    assert "KeyError" in by_model["nosuchmodel"].error_type
    assert by_model["minirocket"].status == "ok"
    assert launcher.calls == [("minirocket", 1000)]


def test_launch_exception_is_recorded_and_loop_continues(tmp_path):
    def exploding_launch(spec, cmd, log_path, timeout_s):
        if cell_key(cmd) == ("minirocket", 10):
            raise FileNotFoundError("no such interpreter")
        (log_path.parent / METRICS_FILE).write_text("{}", encoding="utf-8")
        return LaunchResult(returncode=0, timed_out=False)

    records = run_scaling_experiment(
        models=["minirocket"],
        train_sizes=[10, 100],
        run_dir=tmp_path,
        seed=SEED,
        launch=exploding_launch,
    )
    by_size = {r.train_size: r for r in records}
    assert by_size[10].status == "error"
    assert "FileNotFoundError" in by_size[10].error_type
    assert by_size[100].status == "ok"


def test_launch_failure_is_persisted_to_both_bookkeeping_files(tmp_path):
    def exploding_launch(spec, cmd, log_path, timeout_s):
        raise OSError("boom")

    run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=exploding_launch
    )
    with (tmp_path / RESULTS_CSV_FILE).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["status"] for r in rows] == ["error"]
    status = json.loads((tmp_path / RUN_STATUS_FILE).read_text(encoding="utf-8"))
    assert status[cell_name("minirocket", 1000)]["status"] == "error"


def test_keyboard_interrupt_is_not_swallowed_by_the_launch_guard(tmp_path):
    def interrupting_launch(spec, cmd, log_path, timeout_s):
        raise KeyboardInterrupt

    try:
        run_scaling_experiment(
            models=["minirocket"],
            train_sizes=[1000],
            run_dir=tmp_path,
            seed=SEED,
            launch=interrupting_launch,
        )
    except KeyboardInterrupt:
        return
    raise AssertionError("KeyboardInterrupt must propagate out of run_scaling_experiment")


def test_bookkeeping_files_leave_no_temporary_behind(tmp_path):
    run_single(tmp_path, FakeOutcome(returncode=0, write_metrics=True))
    assert list(tmp_path.glob("*.tmp")) == []


def test_read_log_tail_returns_last_lines_of_a_large_log(tmp_path):
    log_path = tmp_path / "training.log"
    log_path.write_text("".join(f"line {i} {'x' * 200}\n" for i in range(2000)), encoding="utf-8")
    assert log_path.stat().st_size > run_axis2.LOG_TAIL_BYTES

    tail = run_axis2.read_log_tail(log_path, n_lines=5)

    lines = tail.splitlines()
    assert len(lines) == 5
    assert lines[-1].startswith("line 1999")


def test_read_log_tail_finds_a_marker_at_the_very_end(tmp_path):
    log_path = tmp_path / "training.log"
    log_path.write_text("noise\n" * 100000 + "RuntimeError: CUDA out of memory\n", encoding="utf-8")
    assert run_axis2.has_oom_marker(run_axis2.read_log_tail(log_path))


def test_read_log_tail_handles_a_short_log_and_a_missing_one(tmp_path):
    short = tmp_path / "short.log"
    short.write_text("only one line\n", encoding="utf-8")
    assert run_axis2.read_log_tail(short) == "only one line"
    assert run_axis2.read_log_tail(tmp_path / "nope.log") == ""


class FakeProcess:
    def __init__(self, wait_effects, pid: int = 4321) -> None:
        self.wait_effects = list(wait_effects)
        self.pid = pid
        self.returncode = None
        self.kill_calls = 0
        self.wait_timeouts: list = []

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        effect = self.wait_effects.pop(0) if self.wait_effects else 0
        if isinstance(effect, type) and issubclass(effect, BaseException):
            raise effect(cmd="x", timeout=timeout) if effect is subprocess.TimeoutExpired else effect()
        self.returncode = effect
        return effect

    def kill(self):
        self.kill_calls += 1
        self.returncode = -9


def docker_cmd_for(model="litemv", size=1000):
    out_dir = paths.results_dir() / "axes" / "axis2" / "_unit_test" / f"n{size}" / model
    return compose_command(DOCKER_SPEC, model, size, out_dir, SEED)


def test_docker_launch_removes_a_stale_container_before_and_after(tmp_path, monkeypatch):
    removed: list[str] = []
    monkeypatch.setattr(run_axis2, "docker_remove", lambda container: removed.append(container))
    monkeypatch.setattr(run_axis2.subprocess, "Popen", lambda *a, **k: FakeProcess([0]))

    run_axis2.docker_launch(DOCKER_SPEC, docker_cmd_for(), tmp_path / "training.log", timeout_s=1)

    assert removed == ["axis2_litemv_1000", "axis2_litemv_1000"]


def test_docker_launch_removes_the_container_even_when_the_client_raises(tmp_path, monkeypatch):
    removed: list[str] = []
    monkeypatch.setattr(run_axis2, "docker_remove", lambda container: removed.append(container))

    def exploding_popen(*a, **k):
        raise OSError("no docker binary")

    monkeypatch.setattr(run_axis2.subprocess, "Popen", exploding_popen)
    with contextlib.suppress(OSError):
        run_axis2.docker_launch(DOCKER_SPEC, docker_cmd_for(), tmp_path / "training.log", timeout_s=1)
    assert removed.count("axis2_litemv_1000") == 2


def test_docker_launch_wait_after_kill_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(run_axis2, "docker_remove", lambda container: None)
    monkeypatch.setattr(run_axis2, "docker_kill", lambda container: None)
    process = FakeProcess([subprocess.TimeoutExpired, subprocess.TimeoutExpired, -9])
    monkeypatch.setattr(run_axis2.subprocess, "Popen", lambda *a, **k: process)

    result = run_axis2.docker_launch(DOCKER_SPEC, docker_cmd_for(), tmp_path / "training.log", timeout_s=1)

    assert result.timed_out is True
    assert process.kill_calls == 1
    assert None not in process.wait_timeouts[1:]


def test_terminate_process_group_survives_a_child_that_vanishes(monkeypatch):
    monkeypatch.setattr(run_axis2.os, "getpgid", lambda pid: pid, raising=False)

    def vanished_killpg(process_group, sig):
        raise ProcessLookupError

    monkeypatch.setattr(run_axis2.os, "killpg", vanished_killpg, raising=False)
    run_axis2.terminate_process_group(FakeProcess([0]))


def test_terminate_process_group_does_not_wait_forever_on_an_unkillable_child(monkeypatch, caplog):
    monkeypatch.setattr(run_axis2.os, "getpgid", lambda pid: pid, raising=False)
    monkeypatch.setattr(run_axis2.os, "killpg", lambda process_group, sig: None, raising=False)
    process = FakeProcess([subprocess.TimeoutExpired, subprocess.TimeoutExpired])

    run_axis2.terminate_process_group(process, grace_s=0.01)

    assert None not in process.wait_timeouts


def test_native_launch_terminates_the_group_when_the_wait_is_interrupted(tmp_path, monkeypatch):
    terminated: list = []
    monkeypatch.setattr(run_axis2, "terminate_process_group", lambda process, **kwargs: terminated.append(process))
    monkeypatch.setattr(run_axis2.subprocess, "Popen", lambda *a, **k: FakeProcess([KeyboardInterrupt]))

    try:
        run_axis2.native_launch(NATIVE_SPEC, ["true"], tmp_path / "training.log", timeout_s=1)
    except KeyboardInterrupt:
        assert terminated
        return
    raise AssertionError("KeyboardInterrupt must propagate out of native_launch")


def test_cli_sweeps_stale_containers_before_the_run(tmp_path, monkeypatch):
    swept: list[bool] = []
    monkeypatch.setattr(run_axis2, "sweep_stale_containers", lambda: swept.append(True))
    monkeypatch.setattr(run_axis2, "install_shutdown_handler", lambda: None)
    monkeypatch.setattr(run_axis2, "run_scaling_experiment", lambda **kwargs: [])

    run_axis2.main(["--models", "minirocket", "--train-sizes", "1000", "--run-dir", str(tmp_path)])

    assert swept == [True]


def test_plan_function_never_sweeps_containers(tmp_path, monkeypatch):
    swept: list[bool] = []
    monkeypatch.setattr(run_axis2, "sweep_stale_containers", lambda: swept.append(True))
    launcher = RecordingLauncher({("minirocket", 1000): FakeOutcome(returncode=0, write_metrics=True)})

    run_scaling_experiment(models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=launcher)

    assert swept == []


def test_sweep_removes_only_axis2_containers(monkeypatch):
    calls: list[list[str]] = []

    def fake_docker(args):
        calls.append(args)
        return "abc123\ndef456\n" if args[0] == "ps" else ""

    monkeypatch.setattr(run_axis2, "run_docker_quietly", fake_docker)
    run_axis2.sweep_stale_containers()

    assert calls[0] == ["ps", "-aq", "--filter", f"name=^{run_axis2.CONTAINER_NAME_PREFIX}"]
    assert calls[1] == ["rm", "-f", "abc123", "def456"]


def test_sweep_does_nothing_when_no_container_is_stale(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(run_axis2, "run_docker_quietly", lambda args: calls.append(args) or "")
    run_axis2.sweep_stale_containers()
    assert len(calls) == 1


def test_docker_housekeeping_is_inert_without_a_docker_binary(tmp_path, monkeypatch):

    def no_docker(*a, **k):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(run_axis2.subprocess, "run", no_docker)
    assert run_axis2.run_docker_quietly(["ps"]) == ""
    run_axis2.sweep_stale_containers()
    run_axis2.docker_remove("axis2_litemv_1000")

    launcher = RecordingLauncher({("minirocket", 1000): FakeOutcome(returncode=0, write_metrics=True)})
    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=launcher
    )
    assert records[0].status == "ok"


def test_free_ram_reads_meminfo(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       61000000 kB\nMemAvailable:    2048000 kB\nSwapFree: 0 kB\n")
    monkeypatch.setattr(run_axis2, "MEMINFO_PATH", meminfo)
    assert run_axis2.free_ram_mb() == pytest.approx(2000.0)


def test_free_ram_is_empty_when_meminfo_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(run_axis2, "MEMINFO_PATH", tmp_path / "nope")
    assert run_axis2.free_ram_mb() is None


def test_free_vram_reads_the_smallest_device(monkeypatch):
    monkeypatch.setattr(run_axis2, "run_tool_quietly", lambda binary, args: "97233\n1024\n")
    assert run_axis2.free_vram_mb() == pytest.approx(1024.0)


def test_free_vram_is_empty_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(run_axis2, "run_tool_quietly", lambda binary, args: "")
    assert run_axis2.free_vram_mb() is None


def test_wait_for_free_memory_returns_at_once_when_there_is_room(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(run_axis2, "free_ram_mb", lambda: 50_000.0)
    monkeypatch.setattr(run_axis2, "free_vram_mb", lambda: 90_000.0)
    REAL_WAIT_FOR_FREE_MEMORY(sleep=slept.append)
    assert slept == []


def test_wait_for_free_memory_polls_until_the_pressure_drops(monkeypatch):
    slept: list[float] = []
    readings = iter([500.0, 500.0, 50_000.0])
    monkeypatch.setattr(run_axis2, "free_ram_mb", lambda: next(readings))
    monkeypatch.setattr(run_axis2, "free_vram_mb", lambda: 90_000.0)

    REAL_WAIT_FOR_FREE_MEMORY(sleep=slept.append)

    assert len(slept) == 2
    assert all(s == run_axis2.MEMORY_POLL_INTERVAL_S for s in slept)


def test_wait_for_free_memory_gives_up_and_starts_anyway(monkeypatch, caplog):
    slept: list[float] = []
    monkeypatch.setattr(run_axis2, "free_ram_mb", lambda: 1.0)
    monkeypatch.setattr(run_axis2, "free_vram_mb", lambda: 1.0)

    REAL_WAIT_FOR_FREE_MEMORY(sleep=slept.append, max_wait_s=2 * run_axis2.MEMORY_POLL_INTERVAL_S)

    assert len(slept) == 2


def test_wait_for_free_memory_falls_back_to_ram_when_no_gpu_is_visible(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(run_axis2, "free_ram_mb", lambda: 50_000.0)
    monkeypatch.setattr(run_axis2, "free_vram_mb", lambda: None)
    REAL_WAIT_FOR_FREE_MEMORY(sleep=slept.append)
    assert slept == []


def test_wait_for_free_memory_is_inert_when_neither_probe_works(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(run_axis2, "free_ram_mb", lambda: None)
    monkeypatch.setattr(run_axis2, "free_vram_mb", lambda: None)
    REAL_WAIT_FOR_FREE_MEMORY(sleep=slept.append)
    assert slept == []


def test_each_cell_waits_for_free_memory_before_launching(tmp_path, monkeypatch):
    waits: list[bool] = []
    monkeypatch.setattr(run_axis2, "wait_for_free_memory", lambda: waits.append(True))
    launcher = RecordingLauncher(
        {
            ("minirocket", 10): FakeOutcome(returncode=0, write_metrics=True),
            ("minirocket", 100): FakeOutcome(returncode=0, write_metrics=True),
        }
    )
    run_scaling_experiment(models=["minirocket"], train_sizes=[10, 100], run_dir=tmp_path, seed=SEED, launch=launcher)
    assert waits == [True, True]


def test_skipped_cell_does_not_wait_for_memory(tmp_path, monkeypatch):
    run_single(tmp_path, FakeOutcome(returncode=0, write_metrics=True))
    waits: list[bool] = []
    monkeypatch.setattr(run_axis2, "wait_for_free_memory", lambda: waits.append(True))
    run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=boom_launcher
    )
    assert waits == []


def test_malformed_run_status_entry_does_not_end_the_run(tmp_path):
    out_dir = cell_out_dir(tmp_path, "minirocket", 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
    (tmp_path / RUN_STATUS_FILE).write_text(
        json.dumps({cell_name("minirocket", 1000): {"model": "minirocket", "train_size": 1000}}), encoding="utf-8"
    )
    launcher = RecordingLauncher({("minirocket", 1000): FakeOutcome(returncode=0, write_metrics=True)})

    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=launcher
    )

    assert launcher.calls == [("minirocket", 1000)]
    assert records[0].status == "ok"


def test_rerun_clears_the_stale_sentinel_before_starting(tmp_path):
    run_single(tmp_path, FakeOutcome(returncode=137, write_metrics=True))
    seen: list[bool] = []

    def observing_launch(spec, cmd, log_path, timeout_s):
        seen.append((log_path.parent / METRICS_FILE).exists())
        return LaunchResult(returncode=-9, timed_out=True)

    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=observing_launch
    )

    assert seen == [False]
    assert records[0].status == "timeout"


def test_docker_launch_reports_a_timeout_even_if_the_client_outlives_its_kill(tmp_path, monkeypatch):
    monkeypatch.setattr(run_axis2, "docker_remove", lambda container: None)
    monkeypatch.setattr(run_axis2, "docker_kill", lambda container: None)
    process = FakeProcess([subprocess.TimeoutExpired, subprocess.TimeoutExpired, subprocess.TimeoutExpired])
    monkeypatch.setattr(run_axis2.subprocess, "Popen", lambda *a, **k: process)

    result = run_axis2.docker_launch(DOCKER_SPEC, docker_cmd_for(), tmp_path / "training.log", timeout_s=1)

    assert result.timed_out is True
    assert result.returncode != 0


def test_shutdown_handler_turns_sigterm_into_an_exception(monkeypatch):
    installed: dict = {}
    monkeypatch.setattr(run_axis2.signal, "signal", lambda sig, handler: installed.setdefault(sig, handler))

    run_axis2.install_shutdown_handler()

    handler = installed[run_axis2.signal.SIGTERM]
    with pytest.raises(SystemExit):
        handler(run_axis2.signal.SIGTERM, None)


def test_unreadable_status_entry_leads_to_a_rerun_not_a_fake_ok(tmp_path):
    out_dir = cell_out_dir(tmp_path, "minirocket", 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
    entry = {
        "model": "minirocket",
        "train_size": 1000,
        "status": "oom",
        "error_type": "sigkill_137",
        "timestamp_start": "t0",
        "timestamp_end": "t1",
        "duration_s": 1.0,
        "field_from_a_future_schema": "x",
    }
    (tmp_path / RUN_STATUS_FILE).write_text(json.dumps({cell_name("minirocket", 1000): entry}), encoding="utf-8")
    launcher = RecordingLauncher({("minirocket", 1000): FakeOutcome(returncode=0, write_metrics=True)})

    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=launcher
    )

    assert launcher.calls == [("minirocket", 1000)]
    assert records[0].status == "ok"


def test_run_status_that_is_not_an_object_does_not_end_the_run(tmp_path):
    out_dir = cell_out_dir(tmp_path, "minirocket", 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
    (tmp_path / RUN_STATUS_FILE).write_text('["not", "an", "object"]', encoding="utf-8")

    records = run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=boom_launcher
    )

    assert records[0].status == "ok"


def test_failed_relaunch_keeps_the_previous_metrics(tmp_path):
    out_dir = cell_out_dir(tmp_path, "minirocket", 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METRICS_FILE).write_text('{"test_f1_macro": 0.55}', encoding="utf-8")
    run_single(tmp_path, FakeOutcome(returncode=137, write_metrics=True))

    def failing_launch(spec, cmd, log_path, timeout_s):
        raise FileNotFoundError("no interpreter")

    run_scaling_experiment(
        models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=failing_launch
    )

    assert (out_dir / METRICS_FILE).exists()


def test_housekeeping_commands_are_time_bounded(monkeypatch):
    seen: list[dict] = []

    def recording_run(cmd, **kwargs):
        seen.append(kwargs)
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(run_axis2.subprocess, "run", recording_run)

    assert run_axis2.run_tool_quietly("docker", ["ps"]) == ""
    run_axis2.docker_kill("axis2_litemv_1000")
    run_axis2.docker_remove("axis2_litemv_1000")
    assert run_axis2.free_vram_mb() is None

    assert seen
    assert all(kwargs.get("timeout") == run_axis2.TOOL_TIMEOUT_S for kwargs in seen)


@pytest.mark.parametrize("entry", [{}, None], ids=["empty-object", "null"])
def test_falsy_status_entry_is_a_rerun_not_a_silent_ok(tmp_path, entry):
    out_dir = cell_out_dir(tmp_path, "minirocket", 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
    (tmp_path / RUN_STATUS_FILE).write_text(json.dumps({cell_name("minirocket", 1000): entry}), encoding="utf-8")
    launcher = RecordingLauncher({("minirocket", 1000): FakeOutcome(returncode=0, write_metrics=True)})

    run_scaling_experiment(models=["minirocket"], train_sizes=[1000], run_dir=tmp_path, seed=SEED, launch=launcher)

    assert launcher.calls == [("minirocket", 1000)]


def test_missing_binary_stays_quiet_but_a_hang_warns(monkeypatch, caplog):

    def absent(*a, **k):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(run_axis2.subprocess, "run", absent)
    with caplog.at_level("WARNING"):
        assert run_axis2.run_tool_quietly("docker", ["ps"]) == ""
    assert not caplog.records

    def wedged(cmd, **k):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=k.get("timeout"))

    monkeypatch.setattr(run_axis2.subprocess, "run", wedged)
    with caplog.at_level("WARNING"):
        assert run_axis2.run_tool_quietly("docker", ["ps"]) == ""
    assert caplog.records


def test_summary_runs_after_every_finished_size_row(tmp_path, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(run_axis2, "summarize_after_size_row", lambda root, size: calls.append(size))
    outcomes = {(m, s): FakeOutcome(write_metrics=True) for m in ("minirocket", "quant") for s in (10, 100)}

    run_scaling_experiment(
        models=["minirocket", "quant"],
        train_sizes=[10, 100],
        run_dir=tmp_path,
        seed=SEED,
        timeout_s=1,
        launch=RecordingLauncher(outcomes),
    )

    assert calls == [10, 100]


def test_summary_still_runs_when_the_last_cell_of_a_row_is_resumed(tmp_path, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(run_axis2, "summarize_after_size_row", lambda root, size: calls.append(size))
    done_dir = cell_out_dir(tmp_path, "quant", 10)
    done_dir.mkdir(parents=True)
    (done_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
    run_axis2.persist(tmp_path, run_axis2.CellRecord("quant", 10, "ok", None, "t0", "t1", 1.0))

    run_scaling_experiment(
        models=["minirocket", "quant"],
        train_sizes=[10, 100],
        run_dir=tmp_path,
        seed=SEED,
        timeout_s=1,
        launch=RecordingLauncher(
            {
                ("minirocket", 10): FakeOutcome(write_metrics=True),
                **{(m, 100): FakeOutcome(write_metrics=True) for m in ("minirocket", "quant")},
            }
        ),
    )

    assert calls == [10, 100]


def test_summarize_after_a_size_row_swallows_its_failure(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        REAL_SUMMARIZE_AFTER_SIZE_ROW(tmp_path, 10)

    assert any("interim summary" in record.getMessage() for record in caplog.records)


def test_the_launcher_fakes_carry_the_signature_of_the_real_launcher():
    real = list(inspect.signature(run_axis2.default_launch).parameters)
    for fake in (RecordingLauncher.__call__, boom_launcher):
        assert [name for name in inspect.signature(fake).parameters if name != "self"] == real
