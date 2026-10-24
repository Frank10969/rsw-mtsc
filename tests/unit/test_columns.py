import pytest

from lib.columns import ALWAYS_EXCLUDED_COLUMNS, metadata_exclusions
from lib.io import repo_root

EXCLUSIONS = """
[metadata]
columns = ["timestamp"]
keywords = ["station"]

[axis2]
columns = ["cluster_count"]
"""


@pytest.fixture(autouse=True)
def exclusions_file(tmp_path, monkeypatch):
    path = tmp_path / "exclusions.toml"
    path.write_text(EXCLUSIONS, encoding="utf-8")
    monkeypatch.setenv("METADATA_EXCLUSIONS_FILE", str(path))


def test_metadata_section_and_always_excluded_columns():
    config = metadata_exclusions()
    assert set(config["EXCLUDE_METADATA_COLUMNS"]) == {"timestamp", *ALWAYS_EXCLUDED_COLUMNS}
    assert config["EXCLUDE_COLUMN_KEYWORDS"] == ["station"]


def test_axis2_section_adds_columns():
    columns = metadata_exclusions(axis2=True)["EXCLUDE_METADATA_COLUMNS"]
    assert "cluster_count" in columns
    assert "cluster_count" not in metadata_exclusions()["EXCLUDE_METADATA_COLUMNS"]


def test_missing_file_variable_fails_on_use(unset_env):
    unset_env("METADATA_EXCLUSIONS_FILE")
    with pytest.raises(RuntimeError, match="METADATA_EXCLUSIONS_FILE is not set"):
        metadata_exclusions()


def test_example_file_is_readable(monkeypatch):
    monkeypatch.setenv("METADATA_EXCLUSIONS_FILE", str(repo_root() / "metadata_exclusions.example.toml"))
    config = metadata_exclusions(axis2=True)
    assert set(ALWAYS_EXCLUDED_COLUMNS) <= set(config["EXCLUDE_METADATA_COLUMNS"])
