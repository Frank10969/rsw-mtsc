from __future__ import annotations

import sys
from importlib.metadata import version
from types import SimpleNamespace

import pytest

from axes import system_info
from lib.constants import KB_PER_MB

GIT_SHA_LENGTH = 40


AXIS2_MANIFEST_PACKAGES = (
    "numpy",
    "scikit-learn",
    "aeon",
    "tabpfn",
    "torch",
    "xgboost",
    "tensorflow",
    "keras",
    "joblib",
)


def test_package_versions_keeps_the_callers_package_order_and_marks_absent_ones():
    versions = system_info.package_versions((*AXIS2_MANIFEST_PACKAGES, "no-such-package"))

    assert tuple(versions) == (*AXIS2_MANIFEST_PACKAGES, "no-such-package")
    assert versions["numpy"] == version("numpy")
    assert versions["no-such-package"] is None


def test_git_revision_returns_the_manifest_keys():
    revision = system_info.git_revision()

    assert set(revision) == {"git_commit", "git_clean"}
    assert revision["git_commit"] is None or len(revision["git_commit"]) == GIT_SHA_LENGTH


def test_git_revision_returns_empty_fields_outside_a_repository(monkeypatch):

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(system_info.subprocess, "run", no_git)

    assert system_info.git_revision() == {"git_commit": None, "git_clean": None}


def test_peak_ram_mb_is_the_larger_rusage_high_water_mark_in_mb(monkeypatch):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(system_info, "reap_parallel_workers", lambda: None)
    peak_kb = max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )

    assert KB_PER_MB == 1024
    assert system_info.peak_ram_mb() >= peak_kb / KB_PER_MB > 0


def test_peak_ram_reaps_parallel_workers_before_reading(monkeypatch):
    reaped: list[bool] = []
    monkeypatch.setattr(system_info, "reap_parallel_workers", lambda: reaped.append(True))
    system_info.peak_ram_mb()
    assert reaped == [True]


def test_reap_parallel_workers_is_inert_without_joblib_loky(monkeypatch):
    monkeypatch.setattr(system_info, "loky_executor", lambda: (_ for _ in ()).throw(ImportError("gone")))
    system_info.reap_parallel_workers()


def test_process_peak_ram_mb_reads_only_rusage_self_and_never_reaps(monkeypatch):
    monkeypatch.setattr(system_info, "reap_parallel_workers", lambda: pytest.fail())
    readings = {0: 512, 1: 768}
    fake_resource = SimpleNamespace(
        RUSAGE_SELF=0,
        RUSAGE_CHILDREN=1,
        getrusage=lambda who: SimpleNamespace(ru_maxrss=readings[who]),
    )
    monkeypatch.setattr(system_info, "resource", fake_resource)

    assert system_info.process_peak_ram_mb() == 512 / KB_PER_MB


def test_peak_ram_mb_falls_back_when_resource_is_unavailable(monkeypatch):
    reaped: list[bool] = []
    monkeypatch.setattr(system_info, "resource", None)
    monkeypatch.setattr(system_info, "reap_parallel_workers", lambda: reaped.append(True))

    assert system_info.peak_ram_mb() > 0
    assert reaped == [True]


def test_process_peak_ram_mb_falls_back_without_reaping_when_resource_is_unavailable(monkeypatch):
    monkeypatch.setattr(system_info, "resource", None)
    monkeypatch.setattr(system_info, "reap_parallel_workers", lambda: pytest.fail())

    assert system_info.process_peak_ram_mb() > 0


def test_manifest_packages_name_the_libraries_of_both_gpu_axes():
    assert system_info.MANIFEST_PACKAGES == AXIS2_MANIFEST_PACKAGES


def test_peak_vram_mb_reads_torch_counter_when_loaded(monkeypatch):
    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def max_memory_allocated():
            return 256 * 1024 * 1024

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=FakeCuda()))
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    assert system_info.peak_vram_mb() == pytest.approx(256.0)


def test_vram_reports_allocated_and_reserved(monkeypatch):
    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def max_memory_allocated():
            return 256 * 1024 * 1024

        @staticmethod
        def max_memory_reserved():
            return 512 * 1024 * 1024

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=FakeCuda()))
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    assert system_info.peak_vram_mb() == pytest.approx(256.0)
    assert system_info.peak_vram_reserved_mb() == pytest.approx(512.0)


def test_vram_is_empty_not_zero_for_a_cell_that_never_touched_the_gpu(monkeypatch):

    class IdleCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def max_memory_allocated():
            return 0

        @staticmethod
        def max_memory_reserved():
            return 0

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=IdleCuda()))
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    assert system_info.peak_vram_mb() is None
    assert system_info.peak_vram_reserved_mb() is None


def test_container_cell_still_reads_the_tensorflow_counter(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    fake_tf = SimpleNamespace(
        config=SimpleNamespace(experimental=SimpleNamespace(get_memory_info=lambda _: {"peak": 128 * 1024 * 1024}))
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    assert system_info.peak_vram_mb() == pytest.approx(128.0)


def test_tensorflow_zero_peak_is_empty_not_zero(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    fake_tf = SimpleNamespace(
        config=SimpleNamespace(experimental=SimpleNamespace(get_memory_info=lambda _: {"peak": 0}))
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    assert system_info.peak_vram_mb() is None
