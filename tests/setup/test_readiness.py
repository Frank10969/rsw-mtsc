import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from dotenv import dotenv_values

from axes.axis2_architecture_scaling.core.model_groups import DOCKER_MODELS
from axes.axis2_architecture_scaling.run_axis2 import DOCKER_IMAGE, DOCKER_REPO_MOUNT
from lib import paths
from lib.columns import metadata_exclusions
from lib.io import repo_root
from lib.splits.axis3.pool_build import common_columns
from lib.splits.factory_data import REDUCED_PARQUET_FILTERS
from models.tabpfn.models import build_tabpfn_classifier

pytestmark = pytest.mark.requires_env

OPTIONAL_VARIABLES = ("RESULTS_DIR",)
REQUIRED_NAMES = [name for name in dotenv_values(repo_root() / ".env.example") if name not in OPTIONAL_VARIABLES]
INPUT_NAMES = [name for name in REQUIRED_NAMES if name != "DATA_DIR"]
TRAIN_ONE_EPOCH = """
import sys
import numpy as np
import tensorflow as tf
from axes.axis2_architecture_scaling.core.cell import build_estimator
assert tf.config.list_physical_devices("GPU"), "TensorFlow sees no GPU"
X = np.random.default_rng(0).normal(size=(32, 3, 100)).astype("float32")
model = build_estimator(sys.argv[1], 42, 10_000)
model.n_epochs = 1
model.fit(X, np.arange(32) % 4).predict(X)
"""


# These checks read the real .env: the isolation of the root conftest is replaced by a fresh load
# into an os.environ that is restored afterwards, so no variable reaches later tests.
@pytest.fixture(autouse=True)
def isolated_env_file():
    paths.load_env.cache_clear()
    with patch.dict(os.environ):
        yield


def is_set(name):
    paths.load_env()
    return bool(os.environ.get(name))


def is_readable(name):
    if not is_set(name):
        return False
    path = paths.required_path(name)
    return path.is_file() and os.access(path, os.R_OK)


def folder_is_usable(path):
    try:
        existing = next((folder for folder in (path, *path.parents) if folder.exists()), path)
        with tempfile.TemporaryFile(dir=existing):
            return True
    except OSError:
        return False


def docker_succeeds(*arguments):
    docker = shutil.which("docker")
    return docker is not None and subprocess.run([docker, *arguments], capture_output=True).returncode == 0


def run_without_error_details(what, function, show_message=()):
    # a traceback would print the path or content of the file, so only the error type is reported
    try:
        return function()
    except Exception as error:
        failure = error.args[0] if isinstance(error, show_message) else type(error).__name__
    pytest.fail(f"{what}: {failure}", pytrace=False)


@pytest.mark.parametrize("name", REQUIRED_NAMES)
def test_env_variable_is_set(name):
    assert is_set(name), f"{name} is not set"


@pytest.mark.parametrize("name", INPUT_NAMES)
def test_path_behind_env_variable_is_readable(name):
    if not is_set(name):
        pytest.skip(f"{name} is not set")
    assert is_readable(name), f"path behind {name} is missing or not readable"


@pytest.mark.parametrize(("name", "folder"), [("DATA_DIR", paths.data_dir), ("RESULTS_DIR", paths.results_dir)])
def test_folder_exists_or_can_be_created(name, folder):
    if name in REQUIRED_NAMES and not is_set(name):
        pytest.skip(f"{name} is not set")
    usable = folder_is_usable(folder())
    assert usable, f"{name} is not writable or cannot be created"


def test_exclusions_file_loads():
    if not is_readable("METADATA_EXCLUSIONS_FILE"):
        pytest.skip("METADATA_EXCLUSIONS_FILE is not readable")
    run_without_error_details("METADATA_EXCLUSIONS_FILE does not load", lambda: metadata_exclusions(axis2=True))


def test_factory_files_share_the_required_columns():
    if not (is_readable("FACTORY_A_FILE") and is_readable("FACTORY_B_FILE")):
        pytest.skip("FACTORY_A_FILE or FACTORY_B_FILE is not readable")
    columns = run_without_error_details("FACTORY_A_FILE and FACTORY_B_FILE", common_columns, show_message=KeyError)
    missing = {column for column, _, _ in REDUCED_PARQUET_FILTERS} - set(columns)
    assert not missing, f"columns missing in the factory files: {sorted(missing)}"


def test_tabpfn_checkpoint_is_downloaded():
    downloaded = run_without_error_details(
        "TabPFN checkpoint lookup failed", lambda: Path(build_tabpfn_classifier().model_path).is_file()
    )
    assert downloaded, "TabPFN checkpoint is missing"


def test_cuda_is_available():
    available = torch.cuda.is_available()
    assert available, "torch sees no CUDA device"


def test_docker_image_is_present():
    assert shutil.which("docker"), "docker is not on PATH"
    assert docker_succeeds("version"), "docker daemon is not running"
    assert docker_succeeds("image", "inspect", DOCKER_IMAGE), f"docker image {DOCKER_IMAGE} is missing"


@pytest.mark.parametrize("model", DOCKER_MODELS)
def test_docker_model_trains_one_epoch(model):
    if not docker_succeeds("image", "inspect", DOCKER_IMAGE):
        pytest.skip(f"docker image {DOCKER_IMAGE} is missing or the docker daemon is not running")
    command = ["docker", "run", "--rm", "--gpus", "all", "-w", "/tmp", "-e", f"PYTHONPATH={DOCKER_REPO_MOUNT}/src"]
    command += ["-v", f"{repo_root()}:{DOCKER_REPO_MOUNT}:ro", DOCKER_IMAGE, "python3", "-c", TRAIN_ONE_EPOCH, model]
    result = subprocess.run(command, capture_output=True, encoding="utf-8")
    if result.returncode != 0:
        error = result.stderr.replace(str(repo_root()), DOCKER_REPO_MOUNT)[-2000:]
        pytest.fail(f"exit code {result.returncode}: {error}", pytrace=False)
