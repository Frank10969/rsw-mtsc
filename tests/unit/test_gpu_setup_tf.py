from __future__ import annotations

import dataclasses
import logging
import os
import random
import sys
import types
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from lib import gpu_setup_tf
from lib.constants import (
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    REDUCE_LR_FACTOR,
    REDUCE_LR_MIN_LR,
    REDUCE_LR_PATIENCE,
)
from models.fcnn import models as fcnn_models
from models.litemv import models as litemv_models

AEON_TARGET_VERSION = "1.3.0"
OTHER_AEON_VERSION = "0.0.0"


class FakeInternalError(Exception):
    pass


class FakeUnimplementedError(Exception):
    pass


class FakeCallback:
    pass


class FakeKerasCallback:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class FakeReduceLROnPlateau(FakeKerasCallback):
    pass


class FakeEarlyStopping(FakeKerasCallback):
    pass


def build_fake_tensorflow(gpu_names: tuple[str, ...] = (), compute_capability: tuple[int, int] = (8, 0)) -> Any:
    tf: Any = types.ModuleType("tensorflow")
    tf.devices = []
    tf.visible = []
    tf.memory_growth = []
    tf.jit = []
    tf.policies = []
    tf.seeds = []
    tf.errors = SimpleNamespace(InternalError=FakeInternalError, UnimplementedError=FakeUnimplementedError)

    @contextmanager
    def device(name: str) -> Any:
        tf.devices.append(name)
        yield

    def cast(x: Any, dtype: Any, name: str | None = None) -> Any:
        if not tf.devices:
            raise FakeInternalError("gpu kernel failed")
        return ("cast", x, dtype, name, tf.devices[-1])

    gpus = [SimpleNamespace(name=name) for name in gpu_names]
    tf.cast = cast
    tf.device = device
    tf.config = SimpleNamespace(
        list_physical_devices=lambda kind: gpus if kind == "GPU" else [],
        set_visible_devices=lambda devices, kind: tf.visible.append((devices, kind)),
        experimental=SimpleNamespace(
            set_memory_growth=lambda gpu, flag: tf.memory_growth.append((gpu.name, flag)),
            get_device_details=lambda gpu: {"compute_capability": compute_capability},
        ),
        optimizer=SimpleNamespace(set_jit=lambda flag: tf.jit.append(flag)),
    )
    keras: Any = types.ModuleType("tensorflow.keras")
    keras.mixed_precision = SimpleNamespace(set_global_policy=tf.policies.append)
    keras.utils = SimpleNamespace(set_random_seed=tf.seeds.append)
    keras.callbacks = SimpleNamespace(
        Callback=FakeCallback, ReduceLROnPlateau=FakeReduceLROnPlateau, EarlyStopping=FakeEarlyStopping
    )
    tf.keras = keras
    return tf


@pytest.fixture(autouse=True)
def restore_global_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(random.Random, "randint", random.Random.randint)


@pytest.fixture
def install_tensorflow(monkeypatch: pytest.MonkeyPatch) -> Any:
    def install(**kwargs: Any) -> Any:
        tf = build_fake_tensorflow(**kwargs)
        monkeypatch.setitem(sys.modules, "tensorflow", tf)
        monkeypatch.setitem(sys.modules, "tensorflow.keras", tf.keras)
        monkeypatch.setitem(sys.modules, "keras", None)
        return tf

    return install


def test_randint_patch_accepts_float_bounds_and_keeps_the_draws() -> None:
    expected = [random.Random(7).randint(2, 90), random.Random(8).randint(0, 3)]
    for _ in range(3):
        gpu_setup_tf.patch_tfkeras_randint()

    draws = [random.Random(7).randint(2.0, 90.0), random.Random(8).randint(0.0, 3.0)]  # type: ignore[arg-type]

    assert draws == expected
    assert all(isinstance(draw, int) for draw in draws)


def test_cast_patch_retries_on_the_cpu_after_gpu_errors(install_tensorflow: Any) -> None:
    tf = install_tensorflow()
    for _ in range(3):
        gpu_setup_tf.patch_cast_for_blackwell()

    result = tf.cast(5, "float32", name="op_name")

    assert result == ("cast", 5, "float32", "op_name", "/CPU:0")
    assert tf.devices[0] == "/CPU:0"


def test_cast_patch_passes_unrelated_errors_through(install_tensorflow: Any) -> None:
    tf = install_tensorflow()

    def broken_cast(x: Any, dtype: Any, name: str | None = None) -> Any:
        raise ValueError("bad dtype")

    tf.cast = broken_cast
    gpu_setup_tf.patch_cast_for_blackwell()

    with pytest.raises(ValueError, match="bad dtype"):
        tf.cast(1, "float32")


def test_seed_patch_casts_seeds_to_int(install_tensorflow: Any) -> None:
    tf = install_tensorflow()
    for _ in range(3):
        gpu_setup_tf.patch_aeon_seed_cast()

    tf.keras.utils.set_random_seed(42.0)

    assert tf.seeds == [42]
    assert isinstance(tf.seeds[0], int)


class FlakyClassifier:
    attempts: list[Any]

    def __init__(self, file_path: Path, failures: int) -> None:
        self.file_path = file_path
        self.failures = failures
        self.attempts = []

    def _fit(self, X: Any, y: Any) -> str:
        self.attempts.append((X, y))
        if len(self.attempts) <= self.failures:
            raise OSError("checkpoint folder missing")
        return "fitted"


def test_fit_retry_waits_recreates_the_folder_and_fits_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(gpu_setup_tf.time, "sleep", sleeps.append)
    gpu_setup_tf.patch_aeon_fit_retry(FlakyClassifier)
    gpu_setup_tf.patch_aeon_fit_retry(FlakyClassifier)
    classifier = FlakyClassifier(tmp_path / "models" / "run", failures=1)

    assert classifier._fit("X", "y") == "fitted"
    assert classifier.attempts == [("X", "y"), ("X", "y")]
    assert sleeps == [gpu_setup_tf.AEON_FIT_RETRY_DELAY_S]
    assert classifier.file_path.is_dir()


def test_fit_retry_tries_only_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_setup_tf.time, "sleep", lambda seconds: None)

    class Broken(FlakyClassifier):
        pass

    gpu_setup_tf.patch_aeon_fit_retry(Broken)
    classifier = Broken(tmp_path / "run", failures=5)

    with pytest.raises(OSError, match="checkpoint folder missing"):
        classifier._fit("X", "y")
    assert len(classifier.attempts) == 2


def test_configure_gpu_hides_the_gpus_when_disabled(install_tensorflow: Any) -> None:
    tf = install_tensorflow(gpu_names=("gpu0",))

    gpu_setup_tf.configure_gpu({"USE_GPU": False})

    assert tf.visible == [([], "GPU")]
    assert tf.memory_growth == []


def test_configure_gpu_stops_without_gpus(install_tensorflow: Any) -> None:
    tf = install_tensorflow()

    gpu_setup_tf.configure_gpu({"USE_XLA": True, "MIXED_PRECISION": True})

    assert tf.visible == []
    assert tf.memory_growth == []
    assert tf.jit == []
    assert tf.policies == []


@pytest.mark.parametrize(
    ("config", "policies", "jit"),
    [
        ({}, [], []),
        ({"MIXED_PRECISION": True}, ["mixed_float16"], []),
        ({"MIXED_PRECISION": True, "MIXED_PRECISION_POLICY": "mixed_bfloat16"}, ["mixed_bfloat16"], []),
        ({"MIXED_PRECISION_POLICY": "mixed_bfloat16", "USE_XLA": True}, ["mixed_bfloat16"], [True]),
    ],
)
def test_configure_gpu_sets_memory_growth_precision_and_xla(
    install_tensorflow: Any, config: dict[str, Any], policies: list[str], jit: list[bool]
) -> None:
    tf = install_tensorflow(gpu_names=("gpu0", "gpu1"))
    original_cast = tf.cast

    gpu_setup_tf.configure_gpu(config)

    assert tf.memory_growth == [("gpu0", True), ("gpu1", True)]
    assert tf.policies == policies
    assert tf.jit == jit
    assert tf.cast is original_cast


def test_configure_gpu_skips_memory_growth_when_switched_off(install_tensorflow: Any) -> None:
    tf = install_tensorflow(gpu_names=("gpu0",))

    gpu_setup_tf.configure_gpu({"GPU_MEMORY_GROWTH": False})

    assert tf.memory_growth == []


def test_configure_gpu_patches_cast_on_blackwell_cards(
    install_tensorflow: Any, caplog: pytest.LogCaptureFixture
) -> None:
    tf = install_tensorflow(gpu_names=("gpu0",), compute_capability=(12, 0))
    original_cast = tf.cast

    with caplog.at_level(logging.INFO, logger="lib.gpu_setup_tf"):
        gpu_setup_tf.configure_gpu({})

    assert tf.cast is not original_cast
    assert tf.cast(1, "int32") == ("cast", 1, "int32", None, "/CPU:0")
    assert "Blackwell GPU detected (CC 12.0). Cast CPU-fallback enabled." in caplog.messages


def test_configure_gpu_patches_randint_for_float_bounds(install_tensorflow: Any) -> None:
    install_tensorflow()

    gpu_setup_tf.configure_gpu({})

    assert random.Random(5).randint(1.0, 8.0) == random.Random(5).randrange(1, 9)  # type: ignore[arg-type]


def test_configure_gpu_binds_standalone_keras_when_installed(
    install_tensorflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tf = install_tensorflow()
    standalone = types.ModuleType("keras")
    monkeypatch.setitem(sys.modules, "keras", standalone)

    gpu_setup_tf.configure_gpu({})

    assert tf.keras is standalone


def test_configure_gpu_logs_a_failed_memory_growth_and_returns(
    install_tensorflow: Any, caplog: pytest.LogCaptureFixture
) -> None:
    tf = install_tensorflow(gpu_names=("gpu0",))

    def refuse(gpu: Any, flag: bool) -> None:
        raise RuntimeError("devices already initialized")

    tf.config.experimental.set_memory_growth = refuse

    with caplog.at_level(logging.WARNING, logger="lib.gpu_setup_tf"):
        gpu_setup_tf.configure_gpu({"USE_XLA": True})

    assert caplog.messages == ["GPU configuration failed; memory growth may be off: devices already initialized"]
    assert tf.jit == []


class FakeAeonClassifier:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def _fit(self, X: Any, y: Any) -> Any:
        return None

    def _predict_proba(self, X: Any) -> Any:
        return X


def make_fake_aeon(monkeypatch: pytest.MonkeyPatch, version: str) -> Any:
    import aeon

    deep_learning: Any = types.ModuleType("aeon.classification.deep_learning")
    deep_learning.LITETimeClassifier = type("LITETimeClassifier", (FakeAeonClassifier,), {})
    deep_learning.MLPClassifier = type("MLPClassifier", (FakeAeonClassifier,), {})
    monkeypatch.setitem(sys.modules, "aeon.classification.deep_learning", deep_learning)
    monkeypatch.setattr(aeon, "__version__", version)
    return deep_learning


@pytest.fixture
def fake_aeon(monkeypatch: pytest.MonkeyPatch) -> Any:
    return make_fake_aeon(monkeypatch, AEON_TARGET_VERSION)


@pytest.mark.parametrize("apply_patches", [litemv_models.apply_aeon_patches, fcnn_models.apply_aeon_patches])
def test_aeon_patches_require_the_target_version(
    monkeypatch: pytest.MonkeyPatch, install_tensorflow: Any, apply_patches: Any
) -> None:
    install_tensorflow()
    make_fake_aeon(monkeypatch, OTHER_AEON_VERSION)

    with pytest.raises(AssertionError, match=f"aeon {AEON_TARGET_VERSION} required, got {OTHER_AEON_VERSION}"):
        apply_patches()


def test_litemv_patches_renormalize_probabilities(install_tensorflow: Any, fake_aeon: Any) -> None:
    tf = install_tensorflow()

    litemv_models.apply_aeon_patches()
    litemv_models.apply_aeon_patches()
    classifier = fake_aeon.LITETimeClassifier()
    probabilities = classifier._predict_proba(np.array([[1.0, 3.0], [0.0, 0.0], [2.0, 2.0]]))

    np.testing.assert_array_equal(probabilities, [[0.25, 0.75], [0.5, 0.5], [0.5, 0.5]])
    tf.keras.utils.set_random_seed(9.0)
    assert tf.seeds == [9]


def test_fcnn_patches_leave_probabilities_alone(install_tensorflow: Any, fake_aeon: Any) -> None:
    install_tensorflow()

    fcnn_models.apply_aeon_patches()
    classifier = fake_aeon.MLPClassifier()

    np.testing.assert_array_equal(classifier._predict_proba(np.array([[1.0, 3.0]])), [[1.0, 3.0]])
    assert fake_aeon.MLPClassifier.rsw_patched is True
    assert not hasattr(fake_aeon.MLPClassifier, "rsw_proba_renormalised")


@pytest.fixture
def litemv_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    config = dataclasses.replace(
        litemv_models.CONFIG,
        MODEL_PATH=str(tmp_path / "litemv_models"),
        CHECKPOINT_DIR=str(tmp_path / "litemv_checkpoints"),
    )
    monkeypatch.setattr(litemv_models, "CONFIG", config)
    return config


def test_build_litemv_returns_a_configured_classifier(
    install_tensorflow: Any, fake_aeon: Any, litemv_config: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tf = install_tensorflow(gpu_names=("gpu0",))
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "0")

    classifier = litemv_models.build_litemv(7)

    kwargs = classifier.kwargs
    callbacks = kwargs.pop("callbacks")
    assert isinstance(classifier, fake_aeon.LITETimeClassifier)
    assert kwargs == {
        "n_classifiers": litemv_config.N_CLASSIFIERS,
        "n_epochs": litemv_config.N_EPOCHS,
        "batch_size": litemv_config.BATCH_SIZE,
        "n_filters": litemv_config.N_FILTERS,
        "kernel_size": litemv_config.KERNEL_SIZE,
        "use_litemv": True,
        "random_state": 7,
        "verbose": litemv_config.VERBOSE,
        "file_path": litemv_config.MODEL_PATH,
        "save_best_model": True,
        "best_file_name": litemv_config.BEST_FILE_NAME,
    }
    assert [type(callback).__name__ for callback in callbacks] == [
        "FakeReduceLROnPlateau",
        "FakeEarlyStopping",
        "StoppedEpochLogger",
        "EpochCheckpoint",
    ]
    assert callbacks[0].kwargs == {
        "monitor": "loss",
        "factor": REDUCE_LR_FACTOR,
        "patience": REDUCE_LR_PATIENCE,
        "min_lr": REDUCE_LR_MIN_LR,
    }
    assert callbacks[1].kwargs == {
        "monitor": "loss",
        "patience": EARLY_STOPPING_PATIENCE,
        "min_delta": EARLY_STOPPING_MIN_DELTA,
        "restore_best_weights": False,
    }
    assert Path(litemv_config.MODEL_PATH).is_dir()
    assert Path(litemv_config.CHECKPOINT_DIR).is_dir()
    assert tf.memory_growth == [("gpu0", True)]
    assert tf.jit == [True]
    assert tf.policies == ["mixed_bfloat16"]
    assert os.environ["TF_CPP_MIN_LOG_LEVEL"] == "2"


def test_litemv_callbacks_log_the_stop_epoch_and_save_checkpoints(
    install_tensorflow: Any, fake_aeon: Any, litemv_config: Any, caplog: pytest.LogCaptureFixture
) -> None:
    install_tensorflow()
    callbacks = litemv_models.build_litemv(1).kwargs["callbacks"]
    saved: list[str] = []
    checkpoint = callbacks[3]
    checkpoint.model = SimpleNamespace(save=saved.append)

    with caplog.at_level(logging.INFO, logger="models.litemv.models"):
        callbacks[2].on_train_begin()
        for epoch in range(100):
            callbacks[2].on_epoch_end(epoch)
            checkpoint.on_epoch_end(epoch)
        callbacks[2].on_train_end()

    assert saved == [str(Path(litemv_config.CHECKPOINT_DIR) / "ckpt_epoch_100.keras")]
    assert caplog.messages == ["LITE member stopped at epoch 100"]


def test_build_litemv_without_checkpoints_adds_no_checkpoint_callback(
    install_tensorflow: Any, fake_aeon: Any, litemv_config: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_tensorflow()
    config = dataclasses.replace(litemv_config, CHECKPOINT_EVERY_N_EPOCHS=0, SAVE_BEST_MODEL=False)
    monkeypatch.setattr(litemv_models, "CONFIG", config)

    kwargs = litemv_models.build_litemv(1).kwargs

    assert [type(callback).__name__ for callback in kwargs["callbacks"]] == [
        "FakeReduceLROnPlateau",
        "FakeEarlyStopping",
        "StoppedEpochLogger",
    ]
    assert "save_best_model" not in kwargs
    assert "best_file_name" not in kwargs
    assert not Path(litemv_config.CHECKPOINT_DIR).exists()


@pytest.mark.parametrize(
    ("overrides", "policies"),
    [
        ({"MIXED_PRECISION": True}, ["mixed_bfloat16"]),
        ({"MIXED_PRECISION": False, "MIXED_PRECISION_POLICY": "mixed_float16"}, []),
        ({"MIXED_PRECISION": True, "MIXED_PRECISION_POLICY": "mixed_float16"}, []),
    ],
)
def test_build_litemv_replaces_float16_precision_with_a_warning(
    install_tensorflow: Any,
    fake_aeon: Any,
    litemv_config: Any,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, Any],
    policies: list[str],
) -> None:
    tf = install_tensorflow(gpu_names=("gpu0",))
    monkeypatch.setattr(litemv_models, "CONFIG", dataclasses.replace(litemv_config, **overrides))

    with pytest.warns(RuntimeWarning, match="mixed_float16 is not supported by LITEMV; use mixed_bfloat16"):
        litemv_models.build_litemv(1)

    assert tf.policies == policies


def test_build_litemv_is_silent_without_float16(install_tensorflow: Any, fake_aeon: Any, litemv_config: Any) -> None:
    install_tensorflow()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        litemv_models.build_litemv(1)

    assert caught == []


def test_build_fcnn_returns_a_configured_classifier(
    install_tensorflow: Any, fake_aeon: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tf = install_tensorflow(gpu_names=("gpu0",))
    config = dataclasses.replace(fcnn_models.CONFIG, MODEL_PATH=str(tmp_path / "fcnn_models"))
    monkeypatch.setattr(fcnn_models, "CONFIG", config)

    classifier = fcnn_models.build_fcnn(11)

    kwargs = classifier.kwargs
    callbacks = kwargs.pop("callbacks")
    assert isinstance(classifier, fake_aeon.MLPClassifier)
    assert kwargs == {
        "n_layers": config.N_LAYERS,
        "n_units": config.N_UNITS,
        "n_epochs": config.N_EPOCHS,
        "batch_size": config.BATCH_SIZE,
        "random_state": 11,
        "verbose": config.VERBOSE,
        "file_path": config.MODEL_PATH,
        "save_best_model": True,
        "best_file_name": config.BEST_FILE_NAME,
    }
    assert [callback.kwargs for callback in callbacks] == [
        {
            "monitor": "loss",
            "patience": EARLY_STOPPING_PATIENCE,
            "min_delta": EARLY_STOPPING_MIN_DELTA,
            "restore_best_weights": False,
        }
    ]
    assert Path(config.MODEL_PATH).is_dir()
    assert tf.memory_growth == [("gpu0", True)]
    assert tf.policies == []
    assert tf.jit == []
