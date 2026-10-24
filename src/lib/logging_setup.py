"""Logger factory and root logger configuration."""

from __future__ import annotations

import logging
import os
from pathlib import Path

DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return the standard library logger for ``name``."""
    return logging.getLogger(name)


def configure_root(
    level: str | int | None = None,
    fmt: str | None = None,
    log_file: str | Path | None = None,
) -> None:
    """Configure the root logger with a stream handler and an optional log file.

    A stream handler is added only when the root logger has none, and a file
    handler only once per file.

    Parameters
    ----------
    level : str or int, default=None
        Log level; None reads ``LOG_LEVEL`` from the environment, else INFO.
    fmt : str, default=None
        Format string; None uses ``DEFAULT_FORMAT``.
    log_file : str or Path, default=None
        Also log to this file; None logs to the stream only.
    """
    if level is None:
        level = os.environ.get("LOG_LEVEL", "INFO")
    if isinstance(level, str):
        level = level.upper()
    root = logging.getLogger()
    root.setLevel(level)
    formatter = logging.Formatter(fmt or DEFAULT_FORMAT)
    if not root.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if not any(
            isinstance(h, logging.FileHandler) and h.baseFilename == str(log_path.resolve()) for h in root.handlers
        ):
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)


__all__ = ["DEFAULT_FORMAT", "configure_root", "get_logger"]
