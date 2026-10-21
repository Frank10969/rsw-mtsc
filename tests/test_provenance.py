from __future__ import annotations

from importlib.metadata import version
from types import SimpleNamespace

import pytest

resource = pytest.importorskip("resource")

from axes import provenance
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
    versions = provenance.package_versions((*AXIS2_MANIFEST_PACKAGES, "no-such-package"))

    assert tuple(versions) == (*AXIS2_MANIFEST_PACKAGES, "no-such-package")
    assert versions["numpy"] == version("numpy")
    assert versions["no-such-package"] is None


def test_git_revision_returns_the_manifest_keys():
    revision = provenance.git_revision()

    assert set(revision) == {"git_commit", "git_clean"}
    assert revision["git_commit"] is None or len(revision["git_commit"]) == GIT_SHA_LENGTH


def test_git_revision_returns_empty_fields_outside_a_repository(monkeypatch):

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(provenance.subprocess, "run", no_git)

    assert provenance.git_revision() == {"git_commit": None, "git_clean": None}


def test_peak_ram_mb_is_the_larger_rusage_high_water_mark_in_mb(monkeypatch):
    monkeypatch.setattr(provenance, "reap_parallel_workers", lambda: None)
    peak_kb = max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )

    assert KB_PER_MB == 1024
    assert provenance.peak_ram_mb() >= peak_kb / KB_PER_MB > 0


def test_peak_ram_reaps_parallel_workers_before_reading(monkeypatch):
    reaped: list[bool] = []
    monkeypatch.setattr(provenance, "reap_parallel_workers", lambda: reaped.append(True))
    provenance.peak_ram_mb()
    assert reaped == [True]


def test_reap_parallel_workers_is_inert_without_joblib_loky(monkeypatch):
    monkeypatch.setattr(provenance, "loky_executor", lambda: (_ for _ in ()).throw(ImportError("gone")))
    provenance.reap_parallel_workers()


def test_process_peak_ram_mb_reads_only_rusage_self_and_never_reaps(monkeypatch):
    monkeypatch.setattr(provenance, "reap_parallel_workers", lambda: pytest.fail())
    readings = {resource.RUSAGE_SELF: 512, resource.RUSAGE_CHILDREN: 768}
    monkeypatch.setattr(provenance.resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=readings[who]))

    assert provenance.process_peak_ram_mb() == 512 / KB_PER_MB
