import importlib
import pkgutil
import platform
import tomllib
from importlib.metadata import version

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from lib.io import repo_root

PROJECT = tomllib.loads((repo_root() / "pyproject.toml").read_text(encoding="utf-8"))["project"]
REQUIREMENTS = [Requirement(line) for line in PROJECT["dependencies"] + PROJECT["optional-dependencies"]["cpu"]]


def test_python_version():
    assert platform.python_version() in SpecifierSet(PROJECT["requires-python"])


def test_project_is_installed():
    assert version(PROJECT["name"])


@pytest.mark.parametrize("requirement", REQUIREMENTS, ids=lambda requirement: requirement.name)
def test_package_version(requirement):
    assert version(requirement.name) in requirement.specifier


@pytest.mark.parametrize("package", ["lib", "models", "axes"])
def test_every_module_imports(package):
    root = importlib.import_module(package)
    for module in pkgutil.walk_packages(root.__path__, f"{package}."):
        importlib.import_module(module.name)


@pytest.mark.usefixtures("empty_exclusions")
def test_every_native_model_builds():
    from axes.axis2_architecture_scaling.core.cell import MODEL_BUILDERS, build_estimator
    from axes.axis2_architecture_scaling.core.model_groups import DOCKER_MODELS

    for name in MODEL_BUILDERS.keys() - set(DOCKER_MODELS):
        build_estimator(name, 42, 10_000)
