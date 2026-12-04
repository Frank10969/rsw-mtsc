import json
import logging
from pathlib import Path

import numpy as np

from lib.io import close_memmap, read_json, save_metrics_json, serialize, write_metrics


def test_serialize_passes_through_plain_python() -> None:
    assert serialize(1) == 1
    assert serialize(1.5) == 1.5
    assert serialize("text") == "text"
    assert serialize(True) is True
    assert serialize(None) is None


def test_serialize_converts_numpy_scalars() -> None:
    assert serialize(np.int64(7)) == 7
    assert serialize(np.float32(0.5)) == 0.5
    assert isinstance(serialize(np.float64(0.25)), float)


def test_serialize_converts_numpy_array_to_list() -> None:
    out = serialize(np.array([1, 2, 3]))
    assert out == [1, 2, 3]
    assert isinstance(out, list)


def test_serialize_recursive_dict_and_list() -> None:
    payload = {
        "scalar": np.int32(4),
        "vec": np.array([1.0, 2.0]),
        "nested": [np.float64(0.1), {"deep": np.array([3])}],
    }
    out = serialize(payload)
    assert out == {"scalar": 4, "vec": [1.0, 2.0], "nested": [0.1, {"deep": [3]}]}


def test_serialize_converts_path_to_string() -> None:
    path = Path("foo") / "bar.json"
    assert serialize(path) == str(path)


def test_save_metrics_json_roundtrip(tmp_path: Path) -> None:
    metrics = {"accuracy": np.float64(0.95), "labels": np.array([0, 1, 2])}
    out_path = save_metrics_json(metrics, tmp_path / "results", filename="m.json")

    assert out_path.exists()
    assert out_path.parent.is_dir()
    with open(out_path, encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded == {"accuracy": 0.95, "labels": [0, 1, 2]}


def test_save_metrics_json_creates_missing_parent_dirs(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "c"
    out_path = save_metrics_json({"k": 1}, nested)
    assert out_path == nested / "metrics.json"
    assert nested.is_dir()


def test_write_metrics_writes_indented_json_to_metrics_json(tmp_path: Path) -> None:
    write_metrics(tmp_path / "cell", {"test_f1_macro": 0.5, "seed": 42})

    written = (tmp_path / "cell" / "metrics.json").read_text(encoding="utf-8")
    assert written == '{\n  "test_f1_macro": 0.5,\n  "seed": 42\n}'
    assert list((tmp_path / "cell").glob("*.tmp")) == []


def test_read_json_returns_parsed_dict_or_default_when_missing_or_invalid(tmp_path: Path, caplog) -> None:
    valid = tmp_path / "ok.json"
    valid.write_text('{"a": 1, "b": "two"}', encoding="utf-8")
    assert read_json(valid) == {"a": 1, "b": "two"}

    missing = tmp_path / "missing.json"
    assert read_json(missing) is None
    assert read_json(missing, default={"fallback": True}) == {"fallback": True}

    broken = tmp_path / "broken.json"
    broken.write_text("{not valid json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert read_json(broken, default={}) == {}
    assert "unreadable JSON" in caplog.text


def test_close_memmap_releases_handle_and_ignores_plain_arrays(tmp_path: Path) -> None:
    close_memmap(None)
    close_memmap(np.zeros((2, 3), dtype=np.float32))

    path = tmp_path / "sample.dat"
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(2, 3))
    mm[:] = 1.0
    mm.flush()
    close_memmap(mm)
    del mm
    path.unlink()
    assert not path.exists()
