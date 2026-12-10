"""JSON, text and npz input and output helpers."""

import json
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from lib.logging_setup import get_logger

logger = get_logger(__name__)

METRICS_FILE = "metrics.json"


def write_text_atomic(path: str | Path, text: str) -> None:
    """Write UTF-8 text through a temporary file and an atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Serialize a payload to JSON and replace the file atomically."""
    write_text_atomic(path, json.dumps(serialize(payload), indent=2))


def write_npz_atomic(path: Path, arrays: dict[str, Any]) -> None:
    """Write compressed arrays through a temporary file and an atomic rename."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        # file handle, since savez_compressed appends .npz to a path without that suffix
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_metrics(out_dir: Path, record: dict[str, Any]) -> None:
    """Write ``record`` as ``METRICS_FILE`` in ``out_dir``."""
    write_text_atomic(out_dir / METRICS_FILE, json.dumps(record, indent=2))


def serialize(obj: object) -> object:
    """Convert numpy values and paths in nested dicts and lists to JSON types."""
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [serialize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_metrics_json(metrics: dict[str, Any], output_dir: str | Path, filename: str = "metrics.json") -> Path:
    """Write ``metrics`` as JSON after ``serialize`` and return the file path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(serialize(metrics), f, indent=2)
    return out_path


def repo_root() -> Path:
    """Return the repository root."""
    return Path(__file__).resolve().parents[2]


def read_json(path: str | Path, default: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Return the parsed JSON object, or ``default`` if missing or unreadable."""
    path = Path(path)
    if not path.exists():
        return default
    try:
        return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        logger.warning("unreadable JSON at %s (%s); using default", path, exc)
        return default


def load_npz_members(path: str | Path, *keys: str, dtype: Any = None) -> tuple[NDArray[Any], ...]:
    """Return the named arrays of an npz archive, optionally cast to ``dtype``."""
    with np.load(path) as data:
        return tuple(np.asarray(data[key], dtype=dtype) for key in keys)


def close_memmap(array: object) -> None:
    """Close the underlying mmap handle when ``array`` is a numpy memmap.

    Parameters
    ----------
    array : object
        Candidate array or ``numpy.memmap`` instance.
    """
    mmap_handle = getattr(array, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()
