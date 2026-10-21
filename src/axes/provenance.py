from __future__ import annotations

import resource
import subprocess
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from lib.constants import KB_PER_MB
from lib.logging_setup import get_logger

logger = get_logger(__name__)

GIT_TIMEOUT_S = 10


def package_versions(packages: Iterable[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def git_revision() -> dict[str, Any]:
    repo_dir = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=True,
        ).stdout.strip()
        porcelain = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_clean": None}
    return {"git_commit": sha, "git_clean": not porcelain.strip()}


def loky_executor() -> Any:
    from joblib.externals.loky import get_reusable_executor

    return get_reusable_executor()


def reap_parallel_workers() -> None:
    try:
        loky_executor().shutdown(wait=True, kill_workers=True)
    except Exception as exc:
        logger.debug("Could not reap parallel workers before the memory reading: %s", exc)


def peak_ram_mb() -> float:
    reap_parallel_workers()
    peak_kb = max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    return peak_kb / KB_PER_MB


def process_peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / KB_PER_MB
