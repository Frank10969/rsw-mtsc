"""Shared cell and training-base run status and CSV persistence."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

from lib.constants import JSON_INDENT
from lib.io import METRICS_FILE as METRICS_FILE
from lib.io import read_json, serialize, write_text_atomic

MANIFEST_FILE = "manifest.json"
RUN_STATUS_FILE = "run_status.json"
RESULTS_CSV_FILE = "results.csv"

RecordT = TypeVar("RecordT")


def load_run_status(status_path: Path) -> dict[str, Any]:
    """Load the run status file, or an empty dict if missing or not a mapping."""
    data = read_json(status_path, default={})
    return data if isinstance(data, dict) else {}


def restore_prior_record(entry: object, record_cls: Callable[..., RecordT]) -> RecordT | None:
    """Rebuild a status record from a mapping entry, or None if malformed."""
    if not isinstance(entry, dict):
        return None
    try:
        return record_cls(**entry)
    except TypeError:
        return None


def upsert_run_status(status_path: Path, status_key: str, record: Any) -> None:
    """Insert or replace one entry in the run status JSON atomically."""
    data = load_run_status(status_path)
    data[status_key] = serialize(asdict(record))
    write_text_atomic(status_path, json.dumps(data, indent=JSON_INDENT))


def record_key(row: Mapping[str, Any], key_fields: Sequence[str]) -> tuple[str, ...]:
    """Return the stringified composite key for ``row``."""
    return tuple(str(row[field]) for field in key_fields)


def upsert_results_csv(
    csv_path: Path,
    record: Any,
    fieldnames: Sequence[str],
    key_fields: Sequence[str],
) -> None:
    """Insert or replace the row of one record in the results CSV atomically.

    Parameters
    ----------
    csv_path : Path
        Target CSV file path.
    record : dataclass instance
        Status record converted via ``dataclasses.asdict``.
    fieldnames : sequence of str
        Ordered CSV header columns.
    key_fields : sequence of str
        Record fields forming the composite row key.
    """
    payload = asdict(record)
    target_key = record_key(payload, key_fields)
    rows: list[dict[str, str]] = []
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle) if record_key(row, key_fields) != target_key]
    rows.append({key: ("" if value is None else str(value)) for key, value in payload.items()})
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(csv_path, buffer.getvalue())


def persist(
    run_dir: Path,
    status_key: str,
    record: Any,
    fieldnames: Sequence[str],
    key_fields: Sequence[str],
) -> None:
    """Write a status record to the results CSV and the run status JSON.

    Parameters
    ----------
    run_dir : Path
        Run directory containing ``results.csv`` and ``run_status.json``.
    status_key : str
        Entry key in ``run_status.json``.
    record : dataclass instance
        Status record converted via ``dataclasses.asdict``.
    fieldnames : sequence of str
        Ordered CSV header columns for ``results.csv``.
    key_fields : sequence of str
        Record fields forming the composite key in ``results.csv``.
    """
    upsert_results_csv(run_dir / RESULTS_CSV_FILE, record, fieldnames, key_fields)
    upsert_run_status(run_dir / RUN_STATUS_FILE, status_key, record)
