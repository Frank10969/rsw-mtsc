"""Axis 2 scaling grid: one subprocess per cell, with timeouts and resume."""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import matplotlib

from axes.axis2_architecture_scaling.core.cell_layout import cell_name, cell_out_dir, default_run_dir
from axes.axis2_architecture_scaling.core.model_groups import AXIS2_MODELS, DOCKER_MODELS
from axes.axis2_architecture_scaling.run_summary import summarize
from lib import paths
from lib.constants import KB_PER_MB, RANDOM_STATE
from lib.io import repo_root
from lib.logging_setup import configure_root, get_logger
from lib.run_status import METRICS_FILE, RUN_STATUS_FILE, load_run_status
from lib.run_status import RESULTS_CSV_FILE as RESULTS_CSV_FILE
from lib.run_status import persist as persist_record
from lib.run_status import restore_prior_record as restore_record
from lib.run_status import upsert_results_csv as upsert_csv
from lib.run_status import upsert_run_status as upsert_status
from lib.runlog import now_iso
from lib.splits.axis2.subsample_creation import TRAIN_SIZES

logger = get_logger(__name__)

CELL_MODULE = "axes.axis2_architecture_scaling.core.cell"

CELL_TIMEOUT_S = 24 * 3600
POSTHOC_GRACE_S = 30 * 60
TERM_GRACE_S = 10
OOM_EXIT_CODE = 137
SIGKILL_SIGNAL = getattr(signal, "SIGKILL", 9)
LOG_TAIL_LINES = 50
LOG_TAIL_BYTES = 64 * 1024
OOM_LOG_MARKERS = ("out of memory", "outofmemoryerror", "memoryerror")

TRAINING_LOG_FILE = "training.log"

CONTAINER_NAME_PREFIX = "axis2_"
TOOL_TIMEOUT_S = 60

MEMINFO_PATH = Path("/proc/meminfo")
MIN_FREE_RAM_MB = 4096
MIN_FREE_VRAM_MB = 4096
MEMORY_POLL_INTERVAL_S = 60
MEMORY_WAIT_MAX_S = 30 * 60
NVIDIA_SMI_FREE_QUERY = ["--query-gpu=memory.free", "--format=csv,noheader,nounits"]

DEFAULT_TRAIN_SIZES = TRAIN_SIZES

CSV_FIELDS = ("model", "train_size", "status", "error_type", "timestamp_start", "timestamp_end", "duration_s")
CSV_KEY_FIELDS = ("model", "train_size")

DOCKER_IMAGE = "rsw-mtsc:tf-25.02"
DOCKER_SHM_SIZE = "16g"
DOCKER_ULIMIT_MEMLOCK = "memlock=-1"
DOCKER_ULIMIT_STACK = "stack=67108864"
DOCKER_REPO_MOUNT = "/workspace/rsw-mtsc"
DOCKER_DATA_MOUNT = "/data"
DOCKER_RESULTS_MOUNT = "/results"


@dataclass(frozen=True)
class LaunchSpec:
    """How a cell process starts.

    Parameters
    ----------
    kind : {"native", "docker"}
        Launcher type.
    argv_prefix : tuple of str
        Command before the cell arguments.
    image : str, default=None
        Container image for ``kind="docker"``.
    """

    kind: str
    argv_prefix: tuple[str, ...]
    image: str | None = None


@dataclass(frozen=True)
class LaunchResult:
    """Exit state of a cell process.

    Parameters
    ----------
    returncode : int
        Exit code. Negative for a signal.
    timed_out : bool
        Whether the launcher stopped the process after the timeout.
    """

    returncode: int
    timed_out: bool


@dataclass
class CellRecord:
    """Status row of one cell in the run status file and results CSV.

    Parameters
    ----------
    model : str
        Model name.
    train_size : int
        Size of the training subsample.
    status : {"ok", "timeout", "oom", "error"}
        Outcome of the cell.
    error_type : str or None
        Failure detail. None for a clean run.
    timestamp_start, timestamp_end : str
        ISO timestamps of the launch.
    duration_s : float
        Wall time in seconds.
    """

    model: str
    train_size: int
    status: str
    error_type: str | None
    timestamp_start: str
    timestamp_end: str
    duration_s: float


NATIVE_SPEC = LaunchSpec(kind="native", argv_prefix=(sys.executable, "-m", CELL_MODULE))
DOCKER_SPEC = LaunchSpec(kind="docker", argv_prefix=("python3", "-m", CELL_MODULE), image=DOCKER_IMAGE)

LAUNCH_SPECS: dict[str, LaunchSpec] = {
    model: DOCKER_SPEC if model in DOCKER_MODELS else NATIVE_SPEC for model in AXIS2_MODELS
}


def docker_container_name(model: str, train_size: int) -> str:
    """Return the container name of a cell."""
    return f"{CONTAINER_NAME_PREFIX}{model}_{train_size}"


def build_plan(
    models: Sequence[str],
    train_sizes: Sequence[int],
) -> list[tuple[str, int]]:
    """Return ``(model, train_size)`` pairs ordered by ascending train size."""
    return [(model, size) for size in sorted(train_sizes) for model in models]


def cell_arguments(model: str, train_size: int, out_dir: str, seed: int) -> list[str]:
    """Return the command line arguments of the cell module for one cell."""
    return ["--model", model, "--train-size", str(train_size), "--out-dir", out_dir, "--seed", str(seed)]


def compose_command(spec: LaunchSpec, model: str, train_size: int, out_dir: str | Path, seed: int) -> list[str]:
    """Return the command line that runs one cell."""
    if spec.kind == "docker":
        return compose_docker_argv(spec, model, train_size, out_dir, seed)
    return [*spec.argv_prefix, *cell_arguments(model, train_size, str(out_dir), seed)]


def compose_docker_argv(spec: LaunchSpec, model: str, train_size: int, out_dir: str | Path, seed: int) -> list[str]:
    """Return the ``docker run`` command for one cell.

    Repository, data and results directories are mounted into the container, and ``out_dir`` is mapped into
    the results mount.

    Raises
    ------
    ValueError
        If ``out_dir`` does not lie under the results directory.
    """
    results_dir = paths.results_dir().resolve()
    relative_out_dir = Path(out_dir).resolve().relative_to(results_dir)
    return [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--name",
        docker_container_name(model, train_size),
        "--ipc=host",
        "--ulimit",
        DOCKER_ULIMIT_MEMLOCK,
        "--ulimit",
        DOCKER_ULIMIT_STACK,
        f"--shm-size={DOCKER_SHM_SIZE}",
        "-e",
        f"DATA_DIR={DOCKER_DATA_MOUNT}",
        "-e",
        f"RESULTS_DIR={DOCKER_RESULTS_MOUNT}",
        "-e",
        f"PYTHONPATH={DOCKER_REPO_MOUNT}/src",
        "-v",
        f"{repo_root()}:{DOCKER_REPO_MOUNT}",
        "-v",
        f"{paths.data_dir().resolve()}:{DOCKER_DATA_MOUNT}",
        "-v",
        f"{results_dir}:{DOCKER_RESULTS_MOUNT}",
        "-w",
        DOCKER_REPO_MOUNT,
        spec.image,
        *spec.argv_prefix,
        *cell_arguments(model, train_size, f"{DOCKER_RESULTS_MOUNT}/{relative_out_dir.as_posix()}", seed),
    ]


def read_log_tail(log_path: str | Path, n_lines: int = LOG_TAIL_LINES) -> str:
    """Return the last lines of a log file, or an empty string if it is missing."""
    path = Path(log_path)
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        handle.seek(max(0, handle.tell() - LOG_TAIL_BYTES))
        chunk = handle.read()
    lines = chunk.decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n_lines:])


def has_oom_marker(log_tail: str) -> bool:
    """Return whether a log excerpt mentions an out-of-memory error."""
    lowered = log_tail.lower()
    return any(marker in lowered for marker in OOM_LOG_MARKERS)


def classify(result: LaunchResult, out_dir: Path, log_tail: str) -> tuple[str, str | None]:
    """Map the exit state of a cell to status and error type.

    Parameters
    ----------
    result : LaunchResult
        Exit state of the cell process.
    out_dir : Path
        Cell output directory.
    log_tail : str
        End of the cell log.

    Returns
    -------
    status : {"ok", "timeout", "oom", "error"}
        Outcome of the cell.
    error_type : str or None
        Failure detail. None for a clean run.
    """
    # metrics are written before the post-hoc stage, so a late timeout keeps them
    if result.timed_out:
        if (out_dir / METRICS_FILE).exists():
            return "ok", "posthoc_timeout"
        return "timeout", "timeout"
    if result.returncode in (OOM_EXIT_CODE, -SIGKILL_SIGNAL):
        return "oom", f"sigkill_{result.returncode}"
    if result.returncode == 0 and (out_dir / METRICS_FILE).exists():
        return "ok", None
    if has_oom_marker(log_tail):
        return "oom", "oom_marker"
    if result.returncode == 0:
        return "error", "no_metrics"
    return "error", f"exit_{result.returncode}"


def terminate_process_group(process: subprocess.Popen, grace_s: float = TERM_GRACE_S) -> None:
    """Send SIGTERM to the process group, then SIGKILL after a grace period."""
    try:
        if hasattr(os, "getpgid") and hasattr(os, "killpg"):
            process_group = os.getpgid(process.pid)
            os.killpg(process_group, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        if hasattr(os, "killpg"):
            os.killpg(process_group, SIGKILL_SIGNAL)
        else:
            process.kill()
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        logger.warning("cell process %s alive after SIGKILL", process.pid)


def native_launch(spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
    """Run a cell as a local subprocess in its own session.

    Output goes to ``log_path``. On timeout or interruption the whole process group is terminated.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout_s)
            return LaunchResult(returncode=returncode, timed_out=False)
        except subprocess.TimeoutExpired:
            terminate_process_group(process)
            return LaunchResult(
                returncode=process.returncode if process.returncode is not None else -SIGKILL_SIGNAL, timed_out=True
            )
        except BaseException:
            terminate_process_group(process)
            raise


def docker_kill(container: str) -> None:
    """Kill a container, ignoring errors."""
    run_docker_quietly(["kill", container])


def run_tool_quietly(binary: str, args: list[str]) -> str:
    """Run a tool and return its stdout, or "" on timeout or missing binary."""
    try:
        completed = subprocess.run([binary, *args], capture_output=True, text=True, timeout=TOOL_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        logger.warning("%s %s timed out (%s)", binary, args, exc)
        return ""
    except OSError as exc:
        logger.debug("%s unavailable (%s)", binary, exc)
        return ""
    return completed.stdout


def run_docker_quietly(args: list[str]) -> str:
    """Run a docker subcommand and return its stdout."""
    return run_tool_quietly("docker", args)


def docker_remove(container: str) -> None:
    """Force-remove a container, ignoring errors."""
    run_docker_quietly(["rm", "-f", container])


def install_shutdown_handler() -> None:
    """Turn SIGTERM into SystemExit so cleanup code runs."""

    def raise_on_sigterm(signum: int, frame: object) -> None:
        raise SystemExit(f"signal {signum}")

    signal.signal(signal.SIGTERM, raise_on_sigterm)


def sweep_stale_containers() -> None:
    """Remove cell containers left over from earlier runs."""
    stale = run_docker_quietly(["ps", "-aq", "--filter", f"name=^{CONTAINER_NAME_PREFIX}"]).split()
    if not stale:
        return
    logger.warning("removing stale containers: %d %s*", len(stale), CONTAINER_NAME_PREFIX)
    run_docker_quietly(["rm", "-f", *stale])


def stop_docker_client(process: subprocess.Popen, container: str) -> int:
    """Kill the container, then the docker client, and return the exit code.

    Parameters
    ----------
    process : subprocess.Popen
        Running ``docker run`` client of the cell.
    container : str
        Name of the cell container.

    Returns
    -------
    int
        Exit code of the client, or ``-SIGKILL`` if the client outlives both kills.
    """
    docker_kill(container)
    try:
        return process.wait(timeout=TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        logger.warning("container %s alive after docker kill", container)
    process.kill()
    try:
        return process.wait(timeout=TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        logger.warning("docker client %s alive after kill", container)
    return -SIGKILL_SIGNAL


def docker_launch(spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
    """Run a cell in a docker container with a timeout.

    The container is removed before and after the run. On timeout the container is killed first, then the
    docker client.
    """
    container = cmd[cmd.index("--name") + 1]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    docker_remove(container)
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
            try:
                returncode = process.wait(timeout=timeout_s)
                return LaunchResult(returncode=returncode, timed_out=False)
            except subprocess.TimeoutExpired:
                return LaunchResult(returncode=stop_docker_client(process, container), timed_out=True)
    finally:
        docker_remove(container)


def default_launch(spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
    """Launch a cell natively or in docker, as the spec says."""
    if spec.kind == "docker":
        return docker_launch(spec, cmd, log_path, timeout_s)
    return native_launch(spec, cmd, log_path, timeout_s)


def free_ram_mb() -> float | None:
    """Return available RAM in MB, or None if unreadable."""
    try:
        for line in MEMINFO_PATH.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / KB_PER_MB
    except (OSError, ValueError, IndexError) as exc:
        logger.debug("%s unreadable (%s)", MEMINFO_PATH, exc)
    return None


def free_vram_mb() -> float | None:
    """Return the smallest free VRAM over all GPUs in MB, or None."""
    values = [int(line) for line in run_tool_quietly("nvidia-smi", NVIDIA_SMI_FREE_QUERY).split() if line.isdigit()]
    return float(min(values)) if values else None


def wait_for_free_memory(
    max_wait_s: float = MEMORY_WAIT_MAX_S,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Wait until free RAM and VRAM reach their minimums or the wait runs out.

    After ``max_wait_s`` the caller proceeds anyway. An unreadable reading does not block.

    Parameters
    ----------
    max_wait_s : float, default=MEMORY_WAIT_MAX_S
        Upper bound on the total wait in seconds.
    sleep : callable, default=time.sleep
        Sleep function, replaceable in tests.
    """
    waited = 0.0
    while waited < max_wait_s:
        ram, vram = free_ram_mb(), free_vram_mb()
        tight = [
            f"{name} {value:.0f} MB free < {threshold:.0f} MB"
            for name, value, threshold in (("RAM", ram, MIN_FREE_RAM_MB), ("VRAM", vram, MIN_FREE_VRAM_MB))
            if value is not None and value < threshold
        ]
        if not tight:
            return
        logger.info("cell start delayed %.0fs: %s", MEMORY_POLL_INTERVAL_S, "; ".join(tight))
        sleep(MEMORY_POLL_INTERVAL_S)
        waited += MEMORY_POLL_INTERVAL_S
    logger.warning("memory tight after %.0fs", max_wait_s)


def restore_prior_record(entry: object) -> CellRecord | None:
    """Rebuild a CellRecord from a status entry, or None if malformed."""
    return restore_record(entry, CellRecord)


def upsert_run_status(status_path: Path, record: CellRecord) -> None:
    """Insert or replace the entry of a cell in the run status file."""
    upsert_status(status_path, cell_name(record.model, record.train_size), record)


def upsert_results_csv(csv_path: Path, record: CellRecord) -> None:
    """Insert or replace the row of a cell in the results CSV."""
    upsert_csv(csv_path, record, CSV_FIELDS, CSV_KEY_FIELDS)


def persist(run_dir: Path, record: CellRecord) -> None:
    """Write a cell record to the results CSV and the run status file."""
    persist_record(run_dir, cell_name(record.model, record.train_size), record, CSV_FIELDS, CSV_KEY_FIELDS)


def summarize_after_size_row(root: Path, train_size: int) -> None:
    """Write an interim summary and continue after logging a failure."""
    try:
        summarize(root)
        logger.info("interim summary n=%d", train_size)
    except Exception as exc:
        logger.warning("interim summary n=%d failed: %s", train_size, exc)


def finished_record(root: Path, model: str, train_size: int) -> CellRecord | None:
    """Return the record of a finished cell, or None if the cell has to run.

    A metrics file without a status entry counts as ok and is recorded as such.
    """
    cell = cell_name(model, train_size)
    if not (cell_out_dir(root, model, train_size) / METRICS_FILE).exists():
        return None

    recorded = load_run_status(root / RUN_STATUS_FILE)
    if cell not in recorded:
        # start and end share one stamp
        # duration of the earlier run is unknown
        stamp = now_iso()
        record = CellRecord(model, train_size, "ok", None, stamp, stamp, 0.0)
        logger.info("cell %s: metrics.json without status -> ok, skip", cell)
        persist(root, record)
        return record

    prior = restore_prior_record(recorded[cell])
    if prior is None:
        logger.warning("cell %s: run_status entry unusable -> rerun", cell)
        return None
    if prior.status != "ok":
        logger.info("cell %s: metrics.json, status %s -> rerun", cell, prior.status)
        return None
    logger.info("cell %s: already ok -> skip", cell)
    return prior


def launch_cell(
    root: Path,
    model: str,
    train_size: int,
    seed: int,
    timeout_s: float,
    launch: Callable[[LaunchSpec, list[str], Path, float], LaunchResult],
    launch_specs: dict[str, LaunchSpec],
) -> CellRecord:
    """Launch one cell and persist its outcome.

    Called for cells that ``finished_record`` marks to run, so a metrics file left by an earlier run is
    stale and gets deleted before the launch. A launch failure is recorded with status ``error``.

    Parameters
    ----------
    root : Path
        Resolved run directory.
    model : str
        Model name.
    train_size : int
        Training subsample size of the cell.
    seed : int
        Random seed of the cell.
    timeout_s : float
        Cell timeout in seconds, before ``POSTHOC_GRACE_S`` is added.
    launch : callable
        Called as ``(spec, cmd, log_path, timeout_s)``, returns a LaunchResult.
    launch_specs : dict of str to LaunchSpec
        Launcher per model.

    Returns
    -------
    CellRecord
        Outcome of the cell, already persisted.
    """
    cell = cell_name(model, train_size)
    out_dir = cell_out_dir(root, model, train_size)
    log_path = out_dir / TRAINING_LOG_FILE
    has_stale_metrics = (out_dir / METRICS_FILE).exists()

    started = now_iso()
    t0 = time.perf_counter()
    try:
        spec = launch_specs[model]
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = compose_command(spec, model, train_size, out_dir, seed)
        wait_for_free_memory()
        if has_stale_metrics:
            (out_dir / METRICS_FILE).unlink(missing_ok=True)  # stale metrics would make classify report this run as ok
        logger.info("cell %s: launching (%s), timeout=%ss", cell, spec.kind, timeout_s)
        # grace period on top of the cell timeout for the post-hoc stage
        result = launch(spec, cmd, log_path, timeout_s + POSTHOC_GRACE_S)
    except Exception as exc:
        # any launch failure becomes an error record, the run goes on with the next cell
        error_type = f"launch_failed_{type(exc).__name__}"
        record = CellRecord(model, train_size, "error", error_type, started, now_iso(), time.perf_counter() - t0)
        persist(root, record)
        logger.warning("cell %s: launch failed (%s: %s)", cell, type(exc).__name__, exc)
        return record
    duration_s = time.perf_counter() - t0
    finished = now_iso()

    status, error_type = classify(result, out_dir, read_log_tail(log_path))
    record = CellRecord(model, train_size, status, error_type, started, finished, duration_s)
    persist(root, record)
    logger.info("cell %s: %s (error_type=%s, duration=%.1fs)", cell, status, error_type, duration_s)
    return record


def run_scaling_experiment(
    models: Sequence[str] = AXIS2_MODELS,
    train_sizes: Sequence[int] = DEFAULT_TRAIN_SIZES,
    run_dir: str | Path | None = None,
    seed: int = RANDOM_STATE,
    timeout_s: float = CELL_TIMEOUT_S,
    launch: Callable[[LaunchSpec, list[str], Path, float], LaunchResult] = default_launch,
    launch_specs: dict[str, LaunchSpec] = LAUNCH_SPECS,
) -> list[CellRecord]:
    """Run every model at every train size, one subprocess per cell.

    Parameters
    ----------
    models : sequence of str, default=AXIS2_MODELS
        Models to run.
    train_sizes : sequence of int, default=DEFAULT_TRAIN_SIZES
        Train sizes. Run in ascending order.
    run_dir : str or Path, default=None
        Run directory. None uses the default run directory.
    seed : int, default=RANDOM_STATE
        Random seed of every cell.
    timeout_s : float, default=CELL_TIMEOUT_S
        Per-cell timeout in seconds. The launcher adds ``POSTHOC_GRACE_S``.
    launch : callable, default=default_launch
        Called as ``(spec, cmd, log_path, timeout_s)``, returns a LaunchResult.
    launch_specs : dict of str to LaunchSpec, default=LAUNCH_SPECS
        Launcher per model.

    Returns
    -------
    records : list of CellRecord
        One record per cell, in plan order.

    Notes
    -----
    Resume rules: a cell with a metrics file and status ok is skipped. A metrics file without a status entry
    is recorded as ok. Any other status or an unusable entry reruns the cell. An interim summary is written
    after each train size.
    """
    root = default_run_dir() if run_dir is None else Path(run_dir)
    records: list[CellRecord] = []
    # groupby needs equal train sizes adjacent, so the plan sorts by size
    for train_size, cells in groupby(build_plan(models, train_sizes), key=itemgetter(1)):
        for model, _ in cells:
            record = finished_record(root, model, train_size)
            if record is None:
                record = launch_cell(root, model, train_size, seed, timeout_s, launch, launch_specs)
            records.append(record)
        summarize_after_size_row(root, train_size)

    counts = Counter(r.status for r in records)
    logger.info("Axis 2 scaling done: %d cells %s (root=%s)", len(records), dict(counts), root)
    return records


def main(argv: list[str] | None = None) -> None:
    """Run the axis 2 scaling grid from the command line."""
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Axis 2 scaling (subprocess cells, timeout, resume).")
    parser.add_argument(
        "--models", nargs="+", default=list(AXIS2_MODELS), help=f"Models to run (default {list(AXIS2_MODELS)})."
    )
    parser.add_argument(
        "--train-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_TRAIN_SIZES),
        help=f"Train sizes, ascending (default {list(DEFAULT_TRAIN_SIZES)}).",
    )
    parser.add_argument("--run-dir", default=None, help="Run folder (default <RESULTS_DIR>/axes/axis2/pooled).")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Seed (default lib.constants.RANDOM_STATE).")
    parser.add_argument(
        "--timeout",
        type=int,
        default=CELL_TIMEOUT_S,
        help=f"Per-cell hard timeout in seconds (default {CELL_TIMEOUT_S}).",
    )
    args = parser.parse_args(argv)

    root = default_run_dir() if args.run_dir is None else Path(args.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    configure_root(log_file=str(root / TRAINING_LOG_FILE))
    install_shutdown_handler()
    sweep_stale_containers()

    records = run_scaling_experiment(
        models=args.models,
        train_sizes=args.train_sizes,
        run_dir=root,
        seed=args.seed,
        timeout_s=args.timeout,
    )
    counts = Counter(r.status for r in records)
    logger.info("finished: %d cells, status counts %s", len(records), dict(counts))


if __name__ == "__main__":
    main()
