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
from axes.axis2_architecture_scaling.core.model_groups import BASELINE_MODELS
from axes.axis2_architecture_scaling.run_summary import summarize
from lib import paths
from lib.constants import KB_PER_MB, RANDOM_STATE
from lib.io import repo_root, serialize, write_text_atomic
from lib.logging_setup import configure_root, get_logger
from lib.runlog import now_iso
from lib.splits.axis2.subsample_creation import TRAIN_SIZES

logger = get_logger(__name__)

RUN_CELL_MODULE = "axes.axis2_architecture_scaling.run_cell"

CELL_TIMEOUT_S = 24 * 3600
POSTHOC_GRACE_S = 30 * 60
TERM_GRACE_S = 10
OOM_EXIT_CODE = 137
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

DEFAULT_MODELS = ("minirocket", "quant", "litemv", "fcnn", "hybrid", "tabpfn_icl", *BASELINE_MODELS)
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
    kind: str
    argv_prefix: tuple[str, ...]
    image: str | None = None


@dataclass(frozen=True)
class LaunchResult:
    returncode: int
    timed_out: bool


@dataclass
class CellRecord:
    model: str
    train_size: int
    status: str
    error_type: str | None
    timestamp_start: str
    timestamp_end: str
    duration_s: float


NATIVE_SPEC = LaunchSpec(kind="native", argv_prefix=(sys.executable, "-m", RUN_CELL_MODULE))
DOCKER_SPEC = LaunchSpec(kind="docker", argv_prefix=("python3", "-m", RUN_CELL_MODULE), image=DOCKER_IMAGE)

LAUNCH_SPECS: dict[str, LaunchSpec] = {
    "minirocket": NATIVE_SPEC,
    "quant": NATIVE_SPEC,
    "litemv": DOCKER_SPEC,
    "fcnn": DOCKER_SPEC,
    "tabpfn_icl": NATIVE_SPEC,
    "hybrid": NATIVE_SPEC,
    "baseline_majority": NATIVE_SPEC,
    "baseline_point": NATIVE_SPEC,
}


def docker_container_name(model: str, train_size: int) -> str:
    return f"{CONTAINER_NAME_PREFIX}{model}_{train_size}"


def build_plan(
    models: Sequence[str],
    train_sizes: Sequence[int],
) -> list[tuple[str, int]]:
    return [(model, size) for size in sorted(train_sizes) for model in models]


def compose_command(spec: LaunchSpec, model: str, train_size: int, out_dir: str | Path, seed: int) -> list[str]:
    if spec.kind == "docker":
        return compose_docker_argv(spec, model, train_size, out_dir, seed)
    return [
        *spec.argv_prefix,
        "--model",
        model,
        "--train-size",
        str(train_size),
        "--out-dir",
        str(out_dir),
        "--seed",
        str(seed),
    ]


def compose_docker_argv(spec: LaunchSpec, model: str, train_size: int, out_dir: str | Path, seed: int) -> list[str]:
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
        "--model",
        model,
        "--train-size",
        str(train_size),
        "--out-dir",
        f"{DOCKER_RESULTS_MOUNT}/{relative_out_dir.as_posix()}",
        "--seed",
        str(seed),
    ]


def read_log_tail(log_path: str | Path, n_lines: int = LOG_TAIL_LINES) -> str:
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
    lowered = log_tail.lower()
    return any(marker in lowered for marker in OOM_LOG_MARKERS)


def classify(result: LaunchResult, out_dir: Path, log_tail: str) -> tuple[str, str | None]:
    if result.timed_out:
        if (out_dir / METRICS_FILE).exists():
            return "ok", "posthoc_timeout"
        return "timeout", "timeout"
    if result.returncode in (OOM_EXIT_CODE, -signal.SIGKILL):
        return "oom", f"sigkill_{result.returncode}"
    if result.returncode == 0 and (out_dir / METRICS_FILE).exists():
        return "ok", None
    if has_oom_marker(log_tail):
        return "oom", "oom_marker"
    if result.returncode == 0:
        return "error", "no_metrics"
    return "error", f"exit_{result.returncode}"


def terminate_process_group(process: subprocess.Popen, grace_s: float = TERM_GRACE_S) -> None:
    try:
        pgid = os.getpgid(process.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        logger.warning("cell process %s survived SIGKILL (uninterruptible); continuing", process.pid)


def native_launch(spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout_s)
            return LaunchResult(returncode=returncode, timed_out=False)
        except subprocess.TimeoutExpired:
            terminate_process_group(process)
            return LaunchResult(
                returncode=process.returncode if process.returncode is not None else -signal.SIGKILL, timed_out=True
            )
        except BaseException:
            terminate_process_group(process)
            raise


def docker_kill(container: str) -> None:
    run_docker_quietly(["kill", container])


def run_tool_quietly(binary: str, args: list[str]) -> str:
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
    return run_tool_quietly("docker", args)


def docker_remove(container: str) -> None:
    run_docker_quietly(["rm", "-f", container])


def install_shutdown_handler() -> None:

    def raise_on_sigterm(signum: int, frame: object) -> None:
        raise SystemExit(f"driver received signal {signum}")

    signal.signal(signal.SIGTERM, raise_on_sigterm)


def sweep_stale_containers() -> None:
    stale = run_docker_quietly(["ps", "-aq", "--filter", f"name=^{CONTAINER_NAME_PREFIX}"]).split()
    if not stale:
        return
    logger.warning("Removing %d stale %s* container(s) from an earlier run", len(stale), CONTAINER_NAME_PREFIX)
    run_docker_quietly(["rm", "-f", *stale])


def docker_launch(spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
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
                docker_kill(container)
                try:
                    returncode = process.wait(timeout=TERM_GRACE_S)
                except subprocess.TimeoutExpired:
                    logger.warning("container %s did not stop after docker kill; killing the client", container)
                    process.kill()
                    try:
                        returncode = process.wait(timeout=TERM_GRACE_S)
                    except subprocess.TimeoutExpired:
                        logger.warning("client for %s outlived its kill; reporting a timeout", container)
                        returncode = -signal.SIGKILL
                return LaunchResult(returncode=returncode, timed_out=True)
    finally:
        docker_remove(container)


def default_launch(spec: LaunchSpec, cmd: list[str], log_path: Path, timeout_s: float) -> LaunchResult:
    if spec.kind == "docker":
        return docker_launch(spec, cmd, log_path, timeout_s)
    return native_launch(spec, cmd, log_path, timeout_s)


def free_ram_mb() -> float | None:
    try:
        for line in MEMINFO_PATH.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / KB_PER_MB
    except (OSError, ValueError, IndexError) as exc:
        logger.debug("Could not read %s (%s)", MEMINFO_PATH, exc)
    return None


def free_vram_mb() -> float | None:
    values = [int(line) for line in run_tool_quietly("nvidia-smi", NVIDIA_SMI_FREE_QUERY).split() if line.isdigit()]
    return float(min(values)) if values else None


def wait_for_free_memory(
    max_wait_s: float = MEMORY_WAIT_MAX_S,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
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
        logger.info("cell start delayed, waiting %.0fs: %s", MEMORY_POLL_INTERVAL_S, "; ".join(tight))
        sleep(MEMORY_POLL_INTERVAL_S)
        waited += MEMORY_POLL_INTERVAL_S
    logger.warning("Memory still tight after %.0fs; starting the cell anyway", max_wait_s)


def restore_prior_record(entry: object) -> CellRecord | None:
    if not isinstance(entry, dict):
        return None
    try:
        return CellRecord(**entry)
    except TypeError:
        return None


def upsert_run_status(status_path: Path, record: CellRecord) -> None:
    data = load_run_status(status_path)
    data[cell_name(record.model, record.train_size)] = serialize(asdict(record))
    write_text_atomic(status_path, json.dumps(data, indent=2))


def upsert_results_csv(csv_path: Path, record: CellRecord) -> None:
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
    upsert_results_csv(run_dir / RESULTS_CSV_FILE, record)
    upsert_run_status(run_dir / RUN_STATUS_FILE, record)


def summarize_after_size_row(root: Path, train_size: int) -> None:
    try:
        summarize(root)
        logger.info("interim summary written after the n=%d row", train_size)
    except Exception as exc:
        logger.warning("interim summary after the n=%d row failed, continuing: %s", train_size, exc)


def run_scaling_experiment(
    models: Sequence[str] = DEFAULT_MODELS,
    train_sizes: Sequence[int] = DEFAULT_TRAIN_SIZES,
    run_dir: str | Path | None = None,
    seed: int = RANDOM_STATE,
    timeout_s: float = CELL_TIMEOUT_S,
    launch: Callable[[LaunchSpec, list[str], Path, float], LaunchResult] = default_launch,
    launch_specs: dict[str, LaunchSpec] = LAUNCH_SPECS,
) -> list[CellRecord]:
    root = default_run_dir() if run_dir is None else Path(run_dir)
    plan = build_plan(models, train_sizes)
    status_path = root / RUN_STATUS_FILE
    records: list[CellRecord] = []

    finished_size: int | None = None

    for model, train_size in plan:
        if finished_size is not None and train_size != finished_size:
            summarize_after_size_row(root, finished_size)
        finished_size = train_size
        cell = cell_name(model, train_size)
        out_dir = cell_out_dir(root, model, train_size)

        rerun_stale_cell = False
        if (out_dir / METRICS_FILE).exists():
            recorded = load_run_status(status_path)
            prior = restore_prior_record(recorded.get(cell))
            if cell in recorded and prior is None:
                logger.warning("cell %s: run_status entry unusable -> rerun to be safe", cell)
                rerun_stale_cell = True
            elif prior is None:
                stamp = now_iso()
                prior = CellRecord(model, train_size, "ok", None, stamp, stamp, 0.0)
                logger.info("cell %s: metrics.json present, no status recorded -> record ok, skip", cell)
                persist(root, prior)
                records.append(prior)
                continue
            elif prior.status == "ok":
                logger.info("cell %s: already ok -> skip", cell)
                records.append(prior)
                continue
            else:
                logger.info("cell %s: metrics.json present but prior status %s -> rerun", cell, prior.status)
                rerun_stale_cell = True

        started = now_iso()
        t0 = time.perf_counter()
        try:
            spec = launch_specs[model]
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = compose_command(spec, model, train_size, out_dir, seed)
            log_path = out_dir / TRAINING_LOG_FILE
            wait_for_free_memory()
            if rerun_stale_cell:
                (out_dir / METRICS_FILE).unlink(missing_ok=True)
            logger.info("cell %s: launching (%s), timeout=%ss", cell, spec.kind, timeout_s)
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

        status, error_type = classify(result, out_dir, read_log_tail(log_path))
        record = CellRecord(model, train_size, status, error_type, started, finished, duration_s)
        persist(root, record)
        logger.info("cell %s: %s (error_type=%s, duration=%.1fs)", cell, status, error_type, duration_s)
        records.append(record)

    if finished_size is not None:
        summarize_after_size_row(root, finished_size)

    counts = Counter(r.status for r in records)
    logger.info("Axis 2 scaling done: %d cells %s (root=%s)", len(records), dict(counts), root)
    return records


def main(argv: list[str] | None = None) -> None:
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Axis 2 scaling driver (subprocess cells, timeout, resume).")
    parser.add_argument(
        "--models", nargs="+", default=list(DEFAULT_MODELS), help=f"Models to run (default {list(DEFAULT_MODELS)})."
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
    logger.info("Driver finished: %d cells, status counts %s", len(records), dict(counts))


if __name__ == "__main__":
    main()
