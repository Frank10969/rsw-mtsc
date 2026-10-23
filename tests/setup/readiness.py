import os
import shutil
import subprocess
import tomllib
from pathlib import Path

from lib import paths
from lib.io import repo_root

ENV_EXAMPLE = repo_root() / ".env.example"
EXCLUSION_SECTIONS = ("metadata", "axis2")


def example_variable_names(path: Path = ENV_EXAMPLE) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, _ = line.partition("=")
        if separator and not name.startswith("#"):
            names.append(name.strip())
    return names


def is_set(name: str) -> bool:
    paths.load_env()
    return bool(os.environ.get(name))


def target_exists(name: str) -> bool:
    return paths.required_path(name).exists()


def missing_exclusion_sections(path: Path) -> list[str]:
    with path.open("rb") as handle:
        tables = tomllib.load(handle)
    return [section for section in EXCLUSION_SECTIONS if section not in tables]


def docker_image_exists(image: str) -> bool:
    docker = shutil.which("docker")
    if docker is None:
        raise RuntimeError("docker is not on PATH")
    return subprocess.run([docker, "image", "inspect", image], capture_output=True).returncode == 0
