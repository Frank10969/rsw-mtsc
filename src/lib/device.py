"""Torch device selection with one-time logging."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lib.logging_setup import get_logger

if TYPE_CHECKING:
    import torch

logger = get_logger(__name__)

LOGGED_KEYS: set[str] = set()


def log_once(key: str, msg: str) -> None:
    """Log ``msg`` at INFO level the first time ``key`` is seen."""
    if key not in LOGGED_KEYS:
        logger.info(msg)
        LOGGED_KEYS.add(key)


def pick_torch_device() -> torch.device:
    """Return the CUDA device if available, else the CPU device."""
    import torch

    if torch.cuda.is_available():
        log_once("torch", "torch device: cuda")
        return torch.device("cuda")
    log_once("torch", "torch device: cpu")
    return torch.device("cpu")


__all__ = ["pick_torch_device"]
