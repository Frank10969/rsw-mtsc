from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from lib.io import save_metrics_json, write_json_atomic, write_metrics
from lib.run_status import upsert_run_status

RUN_PATH = Path("out") / "run"
NUMPY_PAYLOAD = {
    "count": np.int64(3),
    "score": np.float64(0.5),
    "curve": np.array([1.0, 2.0]),
    "path": RUN_PATH,
    "nested": [{"value": np.float32(0.25)}, [np.int32(7)]],
    "caption": "Café",
}
NUMPY_PAYLOAD_TEXT = """{
  "count": 3,
  "score": 0.5,
  "curve": [
    1.0,
    2.0
  ],
  "path": PATH_JSON,
  "nested": [
    {
      "value": 0.25
    },
    [
      7
    ]
  ],
  "caption": "Caf\\u00e9"
}""".replace("PATH_JSON", json.dumps(str(RUN_PATH)))
PLAIN_PAYLOAD = {"a": 1, "b": [1, 2], "c": {"d": None}}
PLAIN_PAYLOAD_TEXT = '{\n  "a": 1,\n  "b": [\n    1,\n    2\n  ],\n  "c": {\n    "d": null\n  }\n}'


@dataclass
class StatusRecord:
    status: str
    seconds: float


def test_save_metrics_json_defaults_to_metrics_json_and_returns_the_path(tmp_path: Path) -> None:
    path = save_metrics_json(PLAIN_PAYLOAD, tmp_path)

    assert path == tmp_path / "metrics.json"
    assert path.read_text(encoding="utf-8") == PLAIN_PAYLOAD_TEXT


def test_save_metrics_json_creates_the_missing_directory_and_serializes_numpy_values(tmp_path: Path) -> None:
    target = tmp_path / "missing" / "deeper"

    path = save_metrics_json(NUMPY_PAYLOAD, target, "summary.json")

    assert path == target / "summary.json"
    assert path.read_text(encoding="utf-8") == NUMPY_PAYLOAD_TEXT


def test_save_metrics_json_accepts_a_string_directory(tmp_path: Path) -> None:
    path = save_metrics_json(PLAIN_PAYLOAD, str(tmp_path / "text_dir"))

    assert path == tmp_path / "text_dir" / "metrics.json"
    assert json.loads(path.read_text(encoding="utf-8")) == PLAIN_PAYLOAD


def test_write_json_atomic_serializes_numpy_values_with_indent_two(tmp_path: Path) -> None:
    write_json_atomic(tmp_path / "nested" / "out.json", NUMPY_PAYLOAD)

    assert (tmp_path / "nested" / "out.json").read_text(encoding="utf-8") == NUMPY_PAYLOAD_TEXT
    assert not list((tmp_path / "nested").glob("*.tmp"))


def test_write_metrics_writes_plain_values_with_indent_two(tmp_path: Path) -> None:
    write_metrics(tmp_path, PLAIN_PAYLOAD)

    assert (tmp_path / "metrics.json").read_text(encoding="utf-8") == PLAIN_PAYLOAD_TEXT


def test_write_metrics_rejects_numpy_values_without_leaving_a_file(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        write_metrics(tmp_path, {"count": np.int64(3)})

    assert not list(tmp_path.iterdir())


def test_upsert_run_status_keeps_other_keys_and_writes_indent_two(tmp_path: Path) -> None:
    status_path = tmp_path / "run_status.json"

    upsert_run_status(status_path, "first", StatusRecord("done", 1.5))
    upsert_run_status(status_path, "second", StatusRecord("failed", 2.5))
    upsert_run_status(status_path, "first", StatusRecord("done", 3.5))

    expected = {"first": {"status": "done", "seconds": 3.5}, "second": {"status": "failed", "seconds": 2.5}}
    text = status_path.read_text(encoding="utf-8")
    assert json.loads(text) == expected
    assert text == json.dumps(expected, indent=2)
    assert text.startswith('{\n  "first": {\n    "status": "done",')
