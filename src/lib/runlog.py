"""Timestamps and process memory logging."""

from __future__ import annotations

from datetime import UTC, datetime

import psutil

from lib.constants import BYTES_PER_MB
from lib.logging_setup import get_logger

logger = get_logger(__name__)


def now_iso() -> str:
    """Return the current UTC time as an ISO format string."""
    return datetime.now(UTC).isoformat()


def current_rss_mb() -> float:
    """Return the resident set size of this process in MB."""
    return float(psutil.Process().memory_info().rss) / BYTES_PER_MB


def log_rss(label: str) -> None:
    """Log the current resident set size under ``label``."""
    logger.info("[mem] %s: rss=%.0f MB", label, current_rss_mb())


def malloc_trim() -> None:
    """Return freed heap memory to the OS via glibc, a no-op without glibc."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).malloc_trim(0)
    except OSError:
        pass
