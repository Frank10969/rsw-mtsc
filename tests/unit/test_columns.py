from lib.columns import metadata_exclusions
from lib.io import repo_root


def test_example_file_is_readable(monkeypatch):
    monkeypatch.setenv("METADATA_EXCLUSIONS_FILE", str(repo_root() / "metadata_exclusions.example.toml"))
    metadata_exclusions(axis2=True)
