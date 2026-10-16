from __future__ import annotations

import os

import numpy as np
import pytest


def test_setup_rng_accepts_config_dict():
    from lib.seeding import setup_rng

    np.random.seed(999)
    setup_rng({"RANDOM_STATE": 42})
    state_after = np.random.get_state()[1][0]
    np.random.seed(42)
    expected = np.random.get_state()[1][0]
    assert state_after == expected


def test_setup_rng_accepts_int():
    from lib.seeding import setup_rng

    np.random.seed(123)
    setup_rng(42)
    state_after = np.random.get_state()[1][0]
    np.random.seed(42)
    expected = np.random.get_state()[1][0]
    assert state_after == expected


def test_setup_rng_rejects_config_without_random_state():
    from lib.seeding import setup_rng

    with pytest.raises(KeyError):
        setup_rng({"OTHER_KEY": 7})


def test_setup_rng_seeds_python_random_too():
    import random

    from lib.seeding import setup_rng

    setup_rng(7)
    np_first = np.random.random()
    py_first = random.random()

    setup_rng(7)
    np_again = np.random.random()
    py_again = random.random()

    assert np_first == np_again, "numpy RNG not deterministic after setup_rng"
    assert py_first == py_again, "stdlib random RNG not deterministic after setup_rng"


def test_setup_rng_sets_pythonhashseed():
    from lib.seeding import setup_rng

    setup_rng(13)
    assert os.environ.get("PYTHONHASHSEED") == "13"
