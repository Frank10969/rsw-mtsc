"""Axis 2 scaling grid: one subprocess per cell, with timeouts and resume."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

from axes.axis2_architecture_scaling.core.cell_layout import (
    METRICS_FILE,
    RUN_STATUS_FILE,
    cell_name,
    cell_out_dir,
    default_run_dir,
    load_run_status,
)
from axes.axis2_architecture_scaling.core.model_groups import AXIS2_MODELS, DOCKER_MODELS
from axes.axis2_architecture_scaling.run_summary import summarize
from lib import paths
from lib.constants import KB_PER_MB, RANDOM_STATE
from lib.io import repo_root, serialize, write_text_atomic
from lib.logging_setup import configure_root, get_logger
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
RESULTS_CSV_FILE = "results.csv"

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
    """Return the command line arguments of the cell module for one cell.

    Parameters
    ----------
    model : str
        Model name, passed as ``--model``.
    train_size : int
        Number of training samples, passed as ``--train-size``.
    out_dir : str
        Output directory of the cell, passed as ``--out-dir``.
    seed : int
        Random seed, passed as ``--seed``.

    Returns
    -------
    list of str
        The ``--model``, ``--train-size``, ``--out-dir`` and ``--seed`` options with their values.
    """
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
    # Metrics are written before the post-hoc stage, so a late timeout keeps them.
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
    if not isinstance(entry, dict):
        return None
    try:
        return CellRecord(**entry)
    except TypeError:
        return None


def upsert_run_status(status_path: Path, record: CellRecord) -> None:
    """Insert or replace the entry of a cell in the run status file."""
    data = load_run_status(status_path)
    data[cell_name(record.model, record.train_size)] = serialize(asdict(record))
    write_text_atomic(status_path, json.dumps(data, indent=2))


def upsert_results_csv(csv_path: Path, record: CellRecord) -> None:
    """Insert or replace the row of a cell in the results CSV."""
    key = (record.model, str(record.train_size))
    rows: list[dict[str, str]] = []
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = [r for r in csv.DictReader(handle) if (r["model"], r["train_size"]) != key]
    rows.append({k: ("" if v is None else str(v)) for k, v in asdict(record).items()})
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(csv_path, buffer.getvalue())


def persist(run_dir: Path, record: CellRecord) -> None:
    """Write a cell record to the results CSV and the run status file."""
    upsert_results_csv(run_dir / RESULTS_CSV_FILE, record)
    upsert_run_status(run_dir / RUN_STATUS_FILE, record)


def summarize_after_size_row(root: Path, train_size: int) -> None:
    """Write an interim summary and continue after logging a failure."""
    try:
        summarize(root)
        logger.info("interim summary n=%d", train_size)
    except Exception as exc:
        logger.warning("interim summary n=%d failed: %s", train_size, exc)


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
    plan = build_plan(models, train_sizes)
    status_path = root / RUN_STATUS_FILE
    records: list[CellRecord] = []

    finished_size: int | None = None

    # One cell per model and train size, train sizes in ascending order.
    for model, train_size in plan:
        # Interim summary once all cells of the previous train size are done.
        if finished_size is not None and train_size != finished_size:
            summarize_after_size_row(root, finished_size)
        finished_size = train_size
        cell = cell_name(model, train_size)
        out_dir = cell_out_dir(root, model, train_size)

        # Resume: metrics file and recorded status decide skip or rerun.
        rerun_stale_cell = False
        if (out_dir / METRICS_FILE).exists():
            recorded = load_run_status(status_path)
            prior = restore_prior_record(recorded.get(cell))
            if cell in recorded and prior is None:
                logger.warning("cell %s: run_status entry unusable -> rerun", cell)
                rerun_stale_cell = True
            elif prior is None:
                stamp = now_iso()
                prior = CellRecord(model, train_size, "ok", None, stamp, stamp, 0.0)
                logger.info("cell %s: metrics.json without status -> ok, skip", cell)
                persist(root, prior)
                records.append(prior)
                continue
            elif prior.status == "ok":
                logger.info("cell %s: already ok -> skip", cell)
                records.append(prior)
                continue
            else:
                logger.info("cell %s: metrics.json, status %s -> rerun", cell, prior.status)
                rerun_stale_cell = True

        # Launch the cell as a subprocess or container. A launch failure is recorded and the run continues.
        started = now_iso()
        t0 = time.perf_counter()
        try:
            spec = launch_specs[model]
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = compose_command(spec, model, train_size, out_dir, seed)
            log_path = out_dir / TRAINING_LOG_FILE
            wait_for_free_memory()
            if rerun_stale_cell:
                # Stale metrics would make classify report this run as ok.
                (out_dir / METRICS_FILE).unlink(missing_ok=True)
            logger.info("cell %s: launching (%s), timeout=%ss", cell, spec.kind, timeout_s)
            # Grace period on top of the cell timeout for the post-hoc stage.
            result = launch(spec, cmd, log_path, timeout_s + POSTHOC_GRACE_S)
        except Exception as exc:
            record = CellRecord(
                model,
                train_size,
                "error",
                f"launch_failed_{type(exc).__name__}",
                started,
                now_iso(),
                time.perf_counter() - t0,
            )
            persist(root, record)
            logger.warning("cell %s: launch failed (%s: %s)", cell, type(exc).__name__, exc)
            records.append(record)
            continue
        duration_s = time.perf_counter() - t0
        finished = now_iso()

        # Outcome from exit code, metrics file and log tail. Persisted after every cell so a restart can resume.
        status, error_type = classify(result, out_dir, read_log_tail(log_path))
        record = CellRecord(model, train_size, status, error_type, started, finished, duration_s)
        persist(root, record)
        logger.info("cell %s: %s (error_type=%s, duration=%.1fs)", cell, status, error_type, duration_s)
        records.append(record)

    # Summary of the last train size.
    if finished_size is not None:
        summarize_after_size_row(root, finished_size)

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
