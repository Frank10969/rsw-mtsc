import os
import tempfile
from pathlib import Path

if os.name == "nt" and not os.environ.get("NUMBA_CACHE_DIR"):
    cache_dir = Path(tempfile.gettempdir()) / "numba_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)

import pytest

from lib import paths


def pytest_addoption(parser):
    parser.addoption("--run-setup", action="store_true", default=False, help="run the readiness checks in tests/setup")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-setup"):
        return
    skip_setup = pytest.mark.skip(
        reason="needs .env, data, GPU, Docker image and TabPFN weights; run pytest tests/setup --run-setup"
    )
    for item in items:
        if "requires_env" in item.keywords:
            item.add_marker(skip_setup)


@pytest.fixture(autouse=True)
def isolated_env_file(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ENV_FILE", tmp_path / ".env")
    paths.load_env.cache_clear()
    yield tmp_path / ".env"
    paths.load_env.cache_clear()


@pytest.fixture
def unset_env(monkeypatch):
    def unset(*names):
        for name in names:
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)

    return unset


EMPTY_EXCLUSIONS = """
[metadata]
columns = []
keywords = []

[axis2]
columns = []
"""


@pytest.fixture
def empty_exclusions(tmp_path, monkeypatch):
    path = tmp_path / "exclusions.toml"
    path.write_text(EMPTY_EXCLUSIONS, encoding="utf-8")
    monkeypatch.setenv("METADATA_EXCLUSIONS_FILE", str(path))
