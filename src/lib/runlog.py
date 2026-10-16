from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from lib.constants import BYTES_PER_MB
from lib.io import read_json, serialize, write_text_atomic
from lib.logging_setup import get_logger

logger = get_logger(__name__)


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def current_rss_mb() -> float:
    return float(psutil.Process().memory_info().rss) / BYTES_PER_MB


def log_rss(label: str) -> None:
    logger.info("[mem] %s: rss=%.0f MB", label, current_rss_mb())


def malloc_trim() -> None:
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).malloc_trim(0)
    except OSError:
        pass


def write_status(path: str | Path, **fields: Any) -> None:
    write_text_atomic(path, json.dumps(serialize(fields), indent=2))


def detect_prior_abort(status_path: str | Path) -> None:
    path = Path(status_path)
    previous = read_json(path) or {}
    if previous.get("status") == "running":
        logger.warning(
            "Previous run in %s left status='running' (started %s) -- it did not complete; "
            "likely an OS OOM-kill / SIGKILL. Overwriting with the new run.",
            path.parent.name,
            previous.get("started_at"),
        )
