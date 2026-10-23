import pytest


@pytest.fixture(autouse=True)
def isolated_env_file():
    yield
