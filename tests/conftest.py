import pytest

from lib import paths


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
