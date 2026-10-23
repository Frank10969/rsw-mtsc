import subprocess

import pytest

from tests.setup import readiness
from tests.setup.readiness import (
    docker_image_exists,
    example_variable_names,
    is_set,
    missing_exclusion_sections,
    required_variable_names,
    results_dir_is_usable,
    target_exists,
)


def test_example_variable_names_skip_comments_and_blank_lines(tmp_path):
    example = tmp_path / ".env.example"
    example.write_text("# DATA_DIR=\nFACTORY_A_FILE=\n\nRESULTS_DIR=\n", encoding="utf-8")
    assert example_variable_names(example) == ["FACTORY_A_FILE", "RESULTS_DIR"]


def test_is_set_reads_the_env_file_and_rejects_empty_values(isolated_env_file, unset_env):
    unset_env("DATA_DIR", "RESULTS_DIR")
    isolated_env_file.write_text("DATA_DIR=data\nRESULTS_DIR=\n", encoding="utf-8")
    assert is_set("DATA_DIR")
    assert not is_set("RESULTS_DIR")


def test_target_exists_follows_the_path_behind_the_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FACTORY_A_FILE", str(tmp_path / "absent.parquet"))
    assert target_exists("DATA_DIR")
    assert not target_exists("FACTORY_A_FILE")


def test_missing_exclusion_sections_names_absent_tables(tmp_path):
    exclusions = tmp_path / "exclusions.toml"
    exclusions.write_text("[metadata]\ncolumns = []\n", encoding="utf-8")
    assert missing_exclusion_sections(exclusions) == ["axis2"]


def test_docker_image_exists_fails_with_a_clear_message_without_docker(monkeypatch):
    monkeypatch.setattr(readiness.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="docker is not on PATH"):
        docker_image_exists("image:tag")


@pytest.mark.parametrize(("returncode", "expected"), [(0, True), (1, False)])
def test_docker_image_exists_reads_the_inspect_exit_code(monkeypatch, returncode, expected):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(readiness.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(readiness.subprocess, "run", fake_run)
    assert docker_image_exists("image:tag") is expected
    assert calls == [["docker", "image", "inspect", "image:tag"]]


def test_required_variable_names_leave_out_results_dir(tmp_path):
    example = tmp_path / ".env.example"
    example.write_text("DATA_DIR=\nRESULTS_DIR=\nFACTORY_A_FILE=\n", encoding="utf-8")
    assert required_variable_names(example) == ["DATA_DIR", "FACTORY_A_FILE"]


def test_results_dir_is_usable_when_it_exists(tmp_path):
    assert results_dir_is_usable(tmp_path)


def test_results_dir_is_usable_when_the_nearest_existing_parent_is_writable(tmp_path):
    assert results_dir_is_usable(tmp_path / "missing" / "results")


def test_results_dir_is_not_usable_below_a_read_only_parent(monkeypatch, tmp_path):
    checked = []

    def read_only(path, mode):
        checked.append(path)
        return False

    monkeypatch.setattr(readiness.os, "access", read_only)
    assert not results_dir_is_usable(tmp_path / "missing" / "results")
    assert checked == [tmp_path]


def test_results_dir_is_usable_defaults_to_lib_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(readiness.paths, "results_dir", lambda: tmp_path / "results")
    assert results_dir_is_usable()
