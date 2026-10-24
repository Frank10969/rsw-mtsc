import pytest
import torch

from axes.axis2_architecture_scaling.run_axis2 import DOCKER_IMAGE
from lib import paths
from tests.setup.readiness import (
    docker_image_exists,
    is_set,
    missing_exclusion_sections,
    required_variable_names,
    results_dir_is_usable,
    target_exists,
)

pytestmark = pytest.mark.requires_env

REQUIRED_NAMES = required_variable_names()


@pytest.mark.parametrize("name", REQUIRED_NAMES)
def test_env_variable_is_set(name):
    if not is_set(name):
        pytest.fail(f"{name} is not set")


@pytest.mark.parametrize("name", REQUIRED_NAMES)
def test_path_behind_env_variable_exists(name):
    if not is_set(name):
        pytest.skip(f"{name} is not set")
    if not target_exists(name):
        pytest.fail(f"path behind {name} does not exist")


def test_results_dir_exists_or_can_be_created():
    if not results_dir_is_usable():
        pytest.fail("results directory does not exist and its nearest existing parent is not writable")


def test_exclusions_file_has_metadata_and_axis2_sections():
    if not is_set("METADATA_EXCLUSIONS_FILE"):
        pytest.skip("METADATA_EXCLUSIONS_FILE is not set")
    try:
        missing = missing_exclusion_sections(paths.metadata_exclusions_file())
    except OSError:
        pytest.fail("METADATA_EXCLUSIONS_FILE is not readable")
    if missing:
        pytest.fail(f"METADATA_EXCLUSIONS_FILE lacks sections: {', '.join(missing)}")


def test_cuda_is_available():
    assert torch.cuda.is_available(), "torch sees no CUDA device"


def test_docker_image_is_present():
    try:
        present = docker_image_exists(DOCKER_IMAGE)
    except RuntimeError as error:
        pytest.fail(str(error))
    assert present, f"docker image {DOCKER_IMAGE} is missing"
