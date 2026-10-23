from pathlib import Path

import pytest

from lib import paths

VARIABLES = ("DATA_DIR", "FACTORY_A_FILE", "FACTORY_B_FILE", "RESULTS_DIR", "METADATA_EXCLUSIONS_FILE")


def test_missing_variable_fails_on_use_with_its_name(unset_env):
    unset_env(*VARIABLES)
    with pytest.raises(RuntimeError, match="DATA_DIR is not set"):
        paths.data_dir()
    with pytest.raises(RuntimeError, match="FACTORY_A_FILE is not set"):
        paths.factory_file("A")


def test_values_come_from_env_file(isolated_env_file, unset_env):
    unset_env(*VARIABLES)
    isolated_env_file.write_text("DATA_DIR=/from/file\nFACTORY_B_FILE=/from/file/b.parquet\n", encoding="utf-8")
    assert paths.data_dir() == Path("/from/file")
    assert paths.factory_file("B") == Path("/from/file/b.parquet")


def test_shell_variable_takes_precedence_over_env_file(isolated_env_file, unset_env, monkeypatch):
    unset_env(*VARIABLES)
    isolated_env_file.write_text("DATA_DIR=/from/file\n", encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", "/from/shell")
    assert paths.data_dir() == Path("/from/shell")


def test_results_dir_defaults_to_src_results(unset_env):
    unset_env(*VARIABLES)
    assert paths.results_dir() == paths.repo_root() / "src" / "results"
