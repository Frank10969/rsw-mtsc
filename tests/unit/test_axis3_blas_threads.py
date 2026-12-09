from __future__ import annotations

import logging
import os

import pytest

from axes.axis3_heterogeneity.core import base_features
from axes.axis3_heterogeneity.core.base_features import (
    BLAS_THREAD_ENV_VARS,
    BLAS_THREAD_LIMIT_JOBS,
    limit_blas_threads,
)

MANY = BLAS_THREAD_LIMIT_JOBS + 1


@pytest.fixture
def clean_blas_env(unset_env: object) -> None:
    unset_env(*BLAS_THREAD_ENV_VARS)


def pinned() -> list[str | None]:
    return [os.environ.get(name) for name in BLAS_THREAD_ENV_VARS]


def test_many_jobs_pin_every_blas_library_to_one_thread(
    clean_blas_env: None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger=base_features.__name__):
        limit_blas_threads(MANY)

    assert pinned() == ["1"] * len(BLAS_THREAD_ENV_VARS)
    assert caplog.messages == [f"catch22 n_jobs={MANY}: {', '.join(BLAS_THREAD_ENV_VARS)}=1"]


def test_few_jobs_leave_the_environment_alone(clean_blas_env: None) -> None:
    limit_blas_threads(BLAS_THREAD_LIMIT_JOBS)

    assert pinned() == [None] * len(BLAS_THREAD_ENV_VARS)


def test_negative_jobs_count_all_cores(clean_blas_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: MANY)
    limit_blas_threads(-1)
    assert pinned() == ["1"] * len(BLAS_THREAD_ENV_VARS)


@pytest.mark.parametrize("cores", [BLAS_THREAD_LIMIT_JOBS, None])
def test_negative_jobs_on_few_or_unknown_cores_leave_the_environment_alone(
    clean_blas_env: None, monkeypatch: pytest.MonkeyPatch, cores: int | None
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: cores)
    limit_blas_threads(-1)
    assert pinned() == [None] * len(BLAS_THREAD_ENV_VARS)


def test_exported_thread_limits_are_kept(clean_blas_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(BLAS_THREAD_ENV_VARS[0], "4")

    limit_blas_threads(MANY)

    assert pinned() == ["4", *["1"] * (len(BLAS_THREAD_ENV_VARS) - 1)]
