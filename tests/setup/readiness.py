import os
import shutil
import subprocess
from pathlib import Path

from dotenv import dotenv_values

from lib import paths
from lib.io import repo_root

OPTIONAL_VARIABLES = ("RESULTS_DIR",)


def required_variable_names() -> list[str]:
    return [name for name in dotenv_values(repo_root() / ".env.example") if name not in OPTIONAL_VARIABLES]


def is_set(name: str) -> bool:
    paths.load_env()
    return bool(os.environ.get(name))


def is_readable(name: str) -> bool:
    return is_set(name) and os.access(paths.required_path(name), os.R_OK)


def folder_is_usable(path: Path) -> bool:
    existing = next((folder for folder in (path, *path.parents) if folder.exists()), None)
    return existing is not None and os.access(existing, os.W_OK)


def docker_image_exists(image: str) -> bool:
    docker = shutil.which("docker")
    if docker is None:
        raise RuntimeError("docker is not on PATH")
    return subprocess.run([docker, "image", "inspect", image], capture_output=True).returncode == 0
