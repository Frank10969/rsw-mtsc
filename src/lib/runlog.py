from __future__ import annotations

from datetime import UTC, datetime

import psutil

from lib.constants import BYTES_PER_MB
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
