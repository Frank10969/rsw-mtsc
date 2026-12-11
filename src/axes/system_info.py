"""Package versions, git revision and peak memory readings."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

from lib.constants import BYTES_PER_MB, KB_PER_MB
from lib.logging_setup import get_logger

logger = get_logger(__name__)

GIT_TIMEOUT_S = 10

MANIFEST_PACKAGES = (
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


def package_versions(packages: Iterable[str]) -> dict[str, str | None]:
    """Return the installed version per package, or None if not installed."""
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def git_revision() -> dict[str, Any]:
    """Return HEAD commit and clean flag of the work tree, or None if git fails."""
    module_dir = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=module_dir,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=True,
        ).stdout

    try:
        sha = git("rev-parse", "HEAD").strip()
        porcelain = git("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):  # missing git, non-zero exit and timeout alike
        return {"git_commit": None, "git_clean": None}
    return {"git_commit": sha, "git_clean": not porcelain.strip()}


def reap_parallel_workers() -> None:
    """Shut down the loky workers and only log a failure."""
    try:
        from joblib.externals.loky import get_reusable_executor  # inside the try so an import error is only logged

        get_reusable_executor().shutdown(wait=True, kill_workers=True)
    except Exception as exc:
        logger.debug("Could not reap parallel workers before the memory reading: %s", exc)


def psutil_peak_ram_mb() -> float:
    """Return process peak working set or current RSS in MB via psutil."""
    import psutil

    info = psutil.Process().memory_info()
    return float(getattr(info, "peak_wset", info.rss)) / BYTES_PER_MB


def peak_ram_mb() -> float:
    """Return the peak RSS in MB of this process or its largest finished child.

    Notes
    -----
    ``RUSAGE_CHILDREN`` covers only terminated children, so the loky workers are shut down first.
    Falls back to ``psutil`` on non-POSIX hosts without ``resource``.
    """
    reap_parallel_workers()
    if resource is None:
        return psutil_peak_ram_mb()
    peak_kb = max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    return peak_kb / KB_PER_MB


def process_peak_ram_mb() -> float:
    """Return the peak RSS of this process in MB."""
    if resource is None:
        return psutil_peak_ram_mb()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / KB_PER_MB


def torch_cuda_peak(counter: str) -> float | None:
    """Return a torch CUDA memory counter in MB.

    Parameters
    ----------
    counter : str
        Name of a ``torch.cuda`` counter function, e.g. ``"max_memory_allocated"``.

    Returns
    -------
    value : float or None
        Counter in MB. None if torch is not imported, CUDA is unavailable or the counter is zero.
    """
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    value = getattr(torch.cuda, counter)()
    return value / BYTES_PER_MB if value else None


def tensorflow_gpu_peak() -> float | None:
    """Return the TensorFlow peak memory of ``GPU:0`` in MB.

    None if TensorFlow is not imported, the query fails or the peak is zero.
    """
    tensorflow = sys.modules.get("tensorflow")
    if tensorflow is None:
        return None
    try:
        peak = tensorflow.config.experimental.get_memory_info("GPU:0")["peak"] / BYTES_PER_MB
    except Exception:  # any query failure means no reading
        return None
    return peak or None


def peak_vram_mb() -> float | None:
    """Return the peak GPU memory in MB from torch, else TensorFlow, else None.

    Only frameworks that are already imported are read. TensorFlow reports device ``GPU:0``.
    """
    allocated = torch_cuda_peak("max_memory_allocated")
    if allocated is not None:  # a zero torch peak is None here and falls through to TensorFlow
        return allocated
    return tensorflow_gpu_peak()


def peak_vram_reserved_mb() -> float | None:
    """Return the peak memory reserved by the torch CUDA allocator in MB."""
    return torch_cuda_peak("max_memory_reserved")
