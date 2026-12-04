from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from lib.run_status import (
    MANIFEST_FILE,
    METRICS_FILE,
    RESULTS_CSV_FILE,
    RUN_STATUS_FILE,
    load_run_status,
    persist,
    restore_prior_record,
    upsert_results_csv,
    upsert_run_status,
)

CSV_FIELDS = ("name", "size", "status", "error_type", "duration_s")
KEY_FIELDS = ("name", "size")


@dataclass
class SampleRecord:
    name: str
    size: int
    status: str
    error_type: str | None
    duration_s: float


def test_status_layout_constants_match_expected_filenames() -> None:
    assert METRICS_FILE == "metrics.json"
    assert MANIFEST_FILE == "manifest.json"
    assert RUN_STATUS_FILE == "run_status.json"
    assert RESULTS_CSV_FILE == "results.csv"


def test_load_run_status_handles_missing_invalid_and_non_dict_files(tmp_path: Path) -> None:
    missing = tmp_path / RUN_STATUS_FILE
    assert load_run_status(missing) == {}

    non_dict = tmp_path / "list_status.json"
    non_dict.write_text('["not", "a", "mapping"]', encoding="utf-8")
    assert load_run_status(non_dict) == {}

    broken = tmp_path / "broken_status.json"
    broken.write_text("{broken", encoding="utf-8")
    assert load_run_status(broken) == {}

    valid = tmp_path / "valid_status.json"
    valid.write_text(json.dumps({"a@10": {"status": "ok"}}), encoding="utf-8")
    assert load_run_status(valid) == {"a@10": {"status": "ok"}}


def test_restore_prior_record_validates_against_record_type() -> None:
    raw = {"name": "model_a", "size": 100, "status": "ok", "error_type": None, "duration_s": 1.5}
    restored = restore_prior_record(raw, SampleRecord)
    assert restored == SampleRecord("model_a", 100, "ok", None, 1.5)

    assert restore_prior_record("not-a-dict", SampleRecord) is None
    assert restore_prior_record({"name": "model_a"}, SampleRecord) is None
    assert restore_prior_record({**raw, "extra": 1}, SampleRecord) is None


def test_upsert_run_status_inserts_and_overwrites_key_atomically(tmp_path: Path) -> None:
    status_path = tmp_path / RUN_STATUS_FILE
    upsert_run_status(status_path, "model_a@10", SampleRecord("model_a", 10, "error", "exit_1", 2.0))
    upsert_run_status(status_path, "model_b@10", SampleRecord("model_b", 10, "ok", None, 3.0))
    upsert_run_status(status_path, "model_a@10", SampleRecord("model_a", 10, "ok", None, 4.0))

    loaded = json.loads(status_path.read_text(encoding="utf-8"))
    assert set(loaded) == {"model_a@10", "model_b@10"}
    assert loaded["model_a@10"]["status"] == "ok"
    assert loaded["model_a@10"]["duration_s"] == 4.0
    assert loaded["model_b@10"]["status"] == "ok"
    assert list(tmp_path.glob("*.tmp")) == []


def test_upsert_results_csv_replaces_matching_composite_key_without_duplicating(tmp_path: Path) -> None:
    csv_path = tmp_path / RESULTS_CSV_FILE
    upsert_results_csv(csv_path, SampleRecord("model_a", 10, "oom", "sigkill_137", 1.0), CSV_FIELDS, KEY_FIELDS)
    upsert_results_csv(csv_path, SampleRecord("model_a", 100, "ok", None, 5.0), CSV_FIELDS, KEY_FIELDS)
    upsert_results_csv(csv_path, SampleRecord("model_a", 10, "ok", None, 2.5), CSV_FIELDS, KEY_FIELDS)

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert [(r["name"], r["size"], r["status"], r["error_type"]) for r in rows] == [
        ("model_a", "100", "ok", ""),
        ("model_a", "10", "ok", ""),
    ]
    assert list(tmp_path.glob("*.tmp")) == []


def test_persist_writes_both_csv_and_status_files(tmp_path: Path) -> None:
    record = SampleRecord("model_a", 50, "ok", None, 1.25)
    persist(tmp_path, "model_a@50", record, CSV_FIELDS, KEY_FIELDS)

    with (tmp_path / RESULTS_CSV_FILE).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["name"] == "model_a"
    status = json.loads((tmp_path / RUN_STATUS_FILE).read_text(encoding="utf-8"))
    assert status["model_a@50"]["status"] == "ok"
