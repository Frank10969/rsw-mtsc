import os
import shutil
import subprocess
import tomllib
from pathlib import Path

from lib import paths
from lib.io import repo_root

ENV_EXAMPLE = repo_root() / ".env.example"
EXCLUSION_SECTIONS = ("metadata", "axis2")
OPTIONAL_VARIABLES = ("RESULTS_DIR",)


def example_variable_names(path: Path = ENV_EXAMPLE) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, _ = line.partition("=")
        if separator and not name.startswith("#"):
            names.append(name.strip())
    return names


def required_variable_names(path: Path = ENV_EXAMPLE) -> list[str]:
    return [name for name in example_variable_names(path) if name not in OPTIONAL_VARIABLES]


def is_set(name: str) -> bool:
    paths.load_env()
    return bool(os.environ.get(name))


def target_exists(name: str) -> bool:
    return paths.required_path(name).exists()


def results_dir_is_usable(path: Path | None = None) -> bool:
    target = paths.results_dir() if path is None else path
    if target.exists():
        return True
    parent = next((ancestor for ancestor in target.parents if ancestor.exists()), None)
    return parent is not None and os.access(parent, os.W_OK)


def missing_exclusion_sections(path: Path) -> list[str]:
    with path.open("rb") as handle:
        tables = tomllib.load(handle)
    return [section for section in EXCLUSION_SECTIONS if section not in tables]


def docker_image_exists(image: str) -> bool:
    docker = shutil.which("docker")
    if docker is None:
        raise RuntimeError("docker is not on PATH")
    return subprocess.run([docker, "image", "inspect", image], capture_output=True).returncode == 0
