"""Machine-specific data and result locations from environment variables."""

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
    """Load the dotenv file once without overriding variables already set."""
    load_dotenv(ENV_FILE)


def required_path(name: str) -> Path:
    """Return the path stored in environment variable ``name``.

    Raises
    ------
    RuntimeError
        If the variable is unset or empty.
    """
    load_env()
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set; add it to .env (see .env.example) or export it in the shell.")
    return Path(value)


def data_dir() -> Path:
    """Return the data directory (``DATA_DIR``)."""
    return required_path("DATA_DIR")


def factory_file(factory: str) -> Path:
    """Return the parquet file of one factory (``FACTORY_<factory>_FILE``)."""
    return required_path(f"FACTORY_{factory}_FILE")


def metadata_exclusions_file() -> Path:
    """Return the metadata exclusions TOML file."""
    return required_path("METADATA_EXCLUSIONS_FILE")


def results_dir() -> Path:
    """Return ``RESULTS_DIR`` if set, else ``DEFAULT_RESULTS_DIR``."""
    load_env()
    value = os.environ.get("RESULTS_DIR")
    return Path(value) if value else DEFAULT_RESULTS_DIR
