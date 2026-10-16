from __future__ import annotations

import functools
import os
from pathlib import Path

from dotenv import load_dotenv

from lib.io import repo_root

ENV_FILE = repo_root() / ".env"
DEFAULT_RESULTS_DIR = repo_root() / "src" / "results"


@functools.cache
def load_env() -> None:
    load_dotenv(ENV_FILE)


def required_path(name: str) -> Path:
    load_env()
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set; add it to .env (see .env.example) or export it in the shell.")
    return Path(value)


def data_dir() -> Path:
    return required_path("DATA_DIR")


def factory_file(factory: str) -> Path:
    return required_path(f"FACTORY_{factory}_FILE")


def metadata_exclusions_file() -> Path:
    return required_path("METADATA_EXCLUSIONS_FILE")


def results_dir() -> Path:
    load_env()
    value = os.environ.get("RESULTS_DIR")
    return Path(value) if value else DEFAULT_RESULTS_DIR
