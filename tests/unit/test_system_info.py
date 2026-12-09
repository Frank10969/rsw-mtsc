from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from axes import system_info
from lib.constants import BYTES_PER_MB

SHA = "0123456789abcdef0123456789abcdef01234567"
PEAK_BYTES = 8 * BYTES_PER_MB
TORCH_BYTES = 4 * BYTES_PER_MB


class FakeRun:
    def __init__(self, outputs: list[str | BaseException]) -> None:
        self.outputs = outputs
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, args: list[str], **kwargs: Any) -> SimpleNamespace:
        self.calls.append((args, kwargs))
        output = self.outputs[len(self.calls) - 1]
        if isinstance(output, BaseException):
            raise output
        return SimpleNamespace(stdout=output)


def patch_run(monkeypatch: pytest.MonkeyPatch, outputs: list[str | BaseException]) -> FakeRun:
    fake = FakeRun(outputs)
    monkeypatch.setattr(system_info.subprocess, "run", fake)
    return fake


def test_git_revision_reports_head_and_clean_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = patch_run(monkeypatch, [f"{SHA}\n", ""])

    assert system_info.git_revision() == {"git_commit": SHA, "git_clean": True}
    assert [args for args, _ in fake.calls] == [["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain"]]
    for _, kwargs in fake.calls:
        assert kwargs == {
            "cwd": Path(system_info.__file__).resolve().parent,
            "capture_output": True,
            "text": True,
            "timeout": system_info.GIT_TIMEOUT_S,
            "check": True,
        }


def test_git_revision_reports_a_dirty_work_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_run(monkeypatch, [SHA, " M src/axes/system_info.py\n"])

    assert system_info.git_revision() == {"git_commit": SHA, "git_clean": False}


@pytest.mark.parametrize(
    "failures",
    [
        [OSError("no git")],
        [subprocess.CalledProcessError(1, "git")],
        [SHA, subprocess.TimeoutExpired("git", 1)],
        [SHA, OSError("gone")],
    ],
)
def test_git_revision_gives_none_values_when_git_fails(
    monkeypatch: pytest.MonkeyPatch, failures: list[str | BaseException]
) -> None:
    patch_run(monkeypatch, failures)

    assert system_info.git_revision() == {"git_commit": None, "git_clean": None}


class FakeExecutor:
    def __init__(self, error: Exception | None) -> None:
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def shutdown(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error


def test_reap_parallel_workers_shuts_the_loky_executor_down(monkeypatch: pytest.MonkeyPatch) -> None:
    import joblib.externals.loky as loky

    executor = FakeExecutor(None)
    monkeypatch.setattr(loky, "get_reusable_executor", lambda: executor)

    system_info.reap_parallel_workers()

    assert executor.calls == [{"wait": True, "kill_workers": True}]


def test_reap_parallel_workers_only_logs_a_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import joblib.externals.loky as loky

    monkeypatch.setattr(loky, "get_reusable_executor", lambda: FakeExecutor(RuntimeError("boom")))

    with caplog.at_level(logging.DEBUG, logger="axes.system_info"):
        system_info.reap_parallel_workers()

    assert [record.getMessage() for record in caplog.records] == [
        "Could not reap parallel workers before the memory reading: boom"
    ]


def test_peak_ram_mb_reaps_workers_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    import joblib.externals.loky as loky

    executor = FakeExecutor(None)
    monkeypatch.setattr(loky, "get_reusable_executor", lambda: executor)

    peak = system_info.peak_ram_mb()

    assert executor.calls == [{"wait": True, "kill_workers": True}]
    assert peak > 0


def fake_torch(available: bool, allocated: int, reserved: int) -> SimpleNamespace:
    cuda = SimpleNamespace(
        is_available=lambda: available,
        max_memory_allocated=lambda: allocated,
        max_memory_reserved=lambda: reserved,
    )
    return SimpleNamespace(cuda=cuda)


def fake_tensorflow(peak: int | None) -> SimpleNamespace:
    def get_memory_info(device: str) -> dict[str, int]:
        if peak is None:
            raise ValueError("no device")
        assert device == "GPU:0"
        return {"peak": peak}

    return SimpleNamespace(config=SimpleNamespace(experimental=SimpleNamespace(get_memory_info=get_memory_info)))


def install_frameworks(monkeypatch: pytest.MonkeyPatch, torch: object | None, tensorflow: object | None) -> None:
    for name, module in (("torch", torch), ("tensorflow", tensorflow)):
        if module is None:
            monkeypatch.delitem(sys.modules, name, raising=False)
        else:
            monkeypatch.setitem(sys.modules, name, module)


TORCH_STATES = {
    "absent": None,
    "cpu_only": fake_torch(False, TORCH_BYTES, TORCH_BYTES),
    "idle": fake_torch(True, 0, 0),
    "busy": fake_torch(True, TORCH_BYTES, 2 * TORCH_BYTES),
}
TENSORFLOW_STATES = {
    "absent": None,
    "failing": fake_tensorflow(None),
    "idle": fake_tensorflow(0),
    "busy": fake_tensorflow(PEAK_BYTES),
}


@pytest.mark.parametrize("torch_state", TORCH_STATES)
@pytest.mark.parametrize("tensorflow_state", TENSORFLOW_STATES)
def test_peak_vram_prefers_torch_then_tensorflow(
    monkeypatch: pytest.MonkeyPatch, torch_state: str, tensorflow_state: str
) -> None:
    install_frameworks(monkeypatch, TORCH_STATES[torch_state], TENSORFLOW_STATES[tensorflow_state])

    if torch_state == "busy":
        expected = 4.0
    elif tensorflow_state == "busy":
        expected = 8.0
    else:
        expected = None
    assert system_info.peak_vram_mb() == expected


def test_peak_vram_reserved_reads_the_reserved_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    install_frameworks(monkeypatch, TORCH_STATES["busy"], None)

    assert system_info.peak_vram_reserved_mb() == 8.0
    install_frameworks(monkeypatch, TORCH_STATES["idle"], None)
    assert system_info.peak_vram_reserved_mb() is None
