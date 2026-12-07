import subprocess
from pathlib import Path

import pytest
import torch

from axes.axis2_architecture_scaling.core.model_groups import DOCKER_MODELS
from axes.axis2_architecture_scaling.run_axis2 import DOCKER_IMAGE, DOCKER_REPO_MOUNT
from lib import paths
from lib.columns import metadata_exclusions
from lib.io import repo_root
from lib.splits.axis3.pool_build import common_columns
from lib.splits.factory_data import REDUCED_PARQUET_FILTERS
from models.tabpfn.models import build_tabpfn_classifier
from tests.setup.readiness import (
    docker_image_exists,
    folder_is_usable,
    is_readable,
    is_set,
    required_variable_names,
)

pytestmark = pytest.mark.requires_env

REQUIRED_NAMES = required_variable_names()
INPUT_NAMES = [name for name in REQUIRED_NAMES if name != "DATA_DIR"]
TRAIN_ONE_EPOCH = """
import sys
import numpy as np
from axes.axis2_architecture_scaling.core.cell import build_estimator
X = np.random.default_rng(0).normal(size=(32, 3, 100)).astype("float32")
model = build_estimator(sys.argv[1], 42, 10_000)
model.n_epochs = 1
model.fit(X, np.arange(32) % 4).predict(X)
"""


# These checks read the real environment, so the isolation of tests/conftest.py is switched off here.
@pytest.fixture(autouse=True)
def isolated_env_file():
    pass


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
    metadata_exclusions(axis2=True)


def test_factory_files_share_the_required_columns():
    if not (is_readable("FACTORY_A_FILE") and is_readable("FACTORY_B_FILE")):
        pytest.skip("FACTORY_A_FILE or FACTORY_B_FILE is not readable")
    missing = {column for column, _, _ in REDUCED_PARQUET_FILTERS} - set(common_columns())
    assert not missing


def test_tabpfn_checkpoint_is_downloaded():
    downloaded = Path(build_tabpfn_classifier().model_path).is_file()
    assert downloaded, "TabPFN checkpoint is missing"


def test_cuda_is_available():
    available = torch.cuda.is_available()
    assert available, "torch sees no CUDA device"


def test_docker_image_is_present():
    present = docker_image_exists(DOCKER_IMAGE)
    assert present, f"docker image {DOCKER_IMAGE} is missing or the docker daemon is not running"


@pytest.mark.parametrize("model", DOCKER_MODELS)
def test_docker_model_trains_one_epoch(model):
    if not docker_image_exists(DOCKER_IMAGE):
        pytest.skip(f"docker image {DOCKER_IMAGE} is missing or the docker daemon is not running")
    command = ["docker", "run", "--rm", "--gpus", "all", "-w", "/tmp", "-e", f"PYTHONPATH={DOCKER_REPO_MOUNT}/src"]
    command += ["-v", f"{repo_root()}:{DOCKER_REPO_MOUNT}:ro", DOCKER_IMAGE, "python3", "-c", TRAIN_ONE_EPOCH, model]
    result = subprocess.run(command, capture_output=True, encoding="utf-8")
    if result.returncode != 0:
        error = result.stderr.replace(str(repo_root()), DOCKER_REPO_MOUNT)[-2000:]
        pytest.fail(f"exit code {result.returncode}: {error}", pytrace=False)
