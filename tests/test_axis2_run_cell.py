from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

pytest.importorskip("resource")

from axes.axis2_architecture_scaling import run_cell as run_cell_module
from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.cell_layout import (
    MANIFEST_FILE,
    METRICS_FILE,
    MODEL_FILE,
    MODEL_KERAS_FILE,
    PROBAS_FILE,
)
from axes.axis2_architecture_scaling.core.model_groups import BASELINE_MODELS, POSTHOC_EXCLUDED_MODELS
from axes.axis2_architecture_scaling.run_axis2 import DEFAULT_MODELS, LAUNCH_SPECS
from axes.axis2_architecture_scaling.run_cell import (
    MODEL_BUILDERS,
    accepts_context,
    build_estimator,
    keras_persist,
    peak_vram_mb,
    persist_model,
    run_cell,
    validation_probabilities,
)
from lib.splits.axis2.subsample_creation import SUBSAMPLE_SUBDIR, axis2_subsample_dir, size_dir
from lib.splits.axis2.val_creation import create_axis2_val
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE
from lib.splits.subsample import save_subsample_npz

CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
N_CLASSES = 4
CHANNELS = 3
SERIES_LENGTH = 8
SEED = 42
GIT_SHA_LENGTH = 40


@pytest.fixture(autouse=True)
def data_dir_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))


class StubEstimator:
    def __init__(self, n_classes: int = N_CLASSES, drop_last_class: bool = False) -> None:
        self.n_classes = n_classes
        self.drop_last_class = drop_last_class

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        n = len(np.asarray(X))
        if self.drop_last_class:
            return np.zeros(n, dtype=int)
        return np.arange(n) % self.n_classes

    def predict_proba(self, X):
        n = len(np.asarray(X))
        return np.full((n, self.n_classes), 1.0 / self.n_classes)


def stub_factory(model: str, seed: int, train_size: int) -> StubEstimator:
    return StubEstimator()


def dropping_factory(model: str, seed: int, train_size: int) -> StubEstimator:
    return StubEstimator(drop_last_class=True)


def write_subsample(data_dir, train_size: int) -> None:
    y = np.arange(train_size) % N_CLASSES
    X = np.zeros((train_size, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    point = np.array([f"p{i}" for i in range(train_size)])
    local_indices = np.arange(train_size)
    save_subsample_npz(
        X, y, point, local_indices, size_dir(axis2_subsample_dir(data_dir), train_size) / "subsample.npz"
    )


def write_frozen_test(split_dir, n_test: int = 12) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    y = np.arange(n_test) % N_CLASSES
    X = np.zeros((n_test, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    point = np.array([f"t{i}" for i in range(n_test)])
    np.savez(split_dir / SPLIT_TEST_FILE, X=X, y=y, point=point.astype("U"), indices=np.arange(n_test))
    meta = {"dataset_name": "synthetic", "classes_raw": CLASSES_RAW}
    (split_dir / SPLIT_META_FILE).write_text(json.dumps(meta), encoding="utf-8")


def prepare(tmp_path):
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    out_dir = tmp_path / "out"
    write_subsample(data_dir, 8)
    write_frozen_test(split_dir)
    return data_dir, split_dir, out_dir


def test_full_runner_path_writes_all_artifacts_and_schema(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    record = run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )

    for artifact in (METRICS_FILE, PROBAS_FILE, MODEL_FILE, MANIFEST_FILE):
        assert (out_dir / artifact).exists()

    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    for key in (
        "test_balanced_accuracy",
        "train_time_s",
        "confusion_matrix",
        "test_f1_macro",
        "model",
        "train_size",
        "seed",
    ):
        assert key in metrics
    assert metrics["model"] == "minirocket"
    assert metrics["train_size"] == 8
    assert metrics["seed"] == SEED
    assert metrics["n_train"] == 8
    assert metrics["n_test"] == 12
    assert record["test_f1_macro"] == metrics["test_f1_macro"]

    with np.load(out_dir / PROBAS_FILE) as d:
        assert set(d.keys()) == {"y_proba_test", "y_pred_test", "y_test"}
        assert d["y_proba_test"].shape == (12, N_CLASSES)
        assert d["y_pred_test"].shape == (12,)
        assert d["y_test"].shape == (12,)


def test_runtime_and_memory_fields_present_and_sane(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    data_dir, split_dir, out_dir = prepare(tmp_path)
    record = run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    for key in ("predict_time_s", "peak_ram_mb", "peak_vram_mb"):
        assert key in record
    assert record["predict_time_s"] > 0
    assert record["peak_ram_mb"] > 0
    assert record["peak_vram_mb"] is None

    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["predict_time_s"] > 0
    assert metrics["peak_ram_mb"] > 0
    assert metrics["peak_vram_mb"] is None


def test_peak_vram_mb_reads_torch_counter_when_loaded(monkeypatch):
    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def max_memory_allocated():
            return 256 * 1024 * 1024

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=FakeCuda()))
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    assert peak_vram_mb() == pytest.approx(256.0)


def test_missing_class_in_pred_is_nan_safe(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    record = run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=dropping_factory
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "test_balanced_accuracy" in metrics
    assert len(metrics["confusion_matrix"]) == N_CLASSES
    assert record["test_f1_macro"] is not None


def test_missing_subsample_aborts_with_generation_command(tmp_path):
    _, split_dir, out_dir = prepare(tmp_path)
    with pytest.raises(FileNotFoundError, match="subsample_creation"):
        run_cell(
            "minirocket",
            8,
            out_dir,
            data_dir=tmp_path / "empty",
            split_dir=split_dir,
            seed=SEED,
            estimator_factory=stub_factory,
        )


def test_manifest_has_versions_seed_and_cell_name(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["cell"] == "minirocket@8"
    assert manifest["seed"] == SEED
    assert manifest["packages"]["numpy"]
    for package in ("numpy", "scikit-learn", "aeon"):
        assert package in manifest["packages"]


def test_manifest_carries_data_pointers(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))

    assert manifest["split_dir"] == "split"
    assert manifest["data_dir"] == "data"
    assert manifest["subsample_variant"] == SUBSAMPLE_SUBDIR


def test_manifest_pins_the_packages_that_carry_the_artefacts(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    packages = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))["packages"]

    for package in ("torch", "xgboost", "tensorflow", "keras", "joblib"):
        assert package in packages


def test_manifest_carries_code_identity(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))

    assert "git_commit" in manifest
    assert "git_clean" in manifest
    assert manifest["git_commit"] is None or len(manifest["git_commit"]) == GIT_SHA_LENGTH


def test_keras_persist_reports_every_ensemble_member_to_the_manifest(tmp_path):
    estimator = FakeEnsembleKerasEstimator(n_members=3)

    artifact = keras_persist(estimator, tmp_path)

    assert artifact == ["model_0.keras", "model_1.keras", "model_2.keras"]
    assert keras_persist(FakeSingleKerasEstimator(), tmp_path) == MODEL_KERAS_FILE


def test_posthoc_records_the_two_values_that_rebuild_the_chain(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))

    assert "posthoc_temperature" in metrics
    assert len(metrics["posthoc_reference_prior"]) == N_CLASSES
    assert sum(metrics["posthoc_reference_prior"]) == pytest.approx(1.0)


def test_posthoc_survives_an_unreadable_calibration_temperature(tmp_path, monkeypatch):

    class OpaqueCalibrator: ...

    assert run_cell_module.calibration_temperature(OpaqueCalibrator()) is None

    monkeypatch.setattr(run_cell_module, "calibration_temperature", lambda calibrator: None)
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))

    assert metrics["posthoc_temperature"] is None
    assert "posthoc_error" not in metrics
    assert metrics["posthoc_test_balanced_accuracy"] is not None


def test_excluded_models_carry_neither_calibration_field(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=calibratable_factory
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))

    assert "posthoc_temperature" not in metrics
    assert "posthoc_reference_prior" not in metrics


def test_dispatch_unknown_model_lists_valid_names():
    with pytest.raises(ValueError, match="minirocket") as exc:
        build_estimator("bogus", SEED, 8)
    assert "bogus" in str(exc.value)


def test_quant_dispatch_uses_gpu_at_every_size():
    for train_size in (1_000, 10_000, 100_000, 1_000_000):
        estimator = build_estimator("quant", SEED, train_size)
        assert estimator.use_gpu is True


class SingleHistoryStub(StubEstimator):
    def fit(self, X, y, sample_weight=None):
        self.history = types.SimpleNamespace(history={"loss": [1.0, 0.5, 0.25]})
        return super().fit(X, y)


class EnsembleHistoryStub(StubEstimator):
    def fit(self, X, y, sample_weight=None):
        self.classifiers_ = [
            types.SimpleNamespace(history=types.SimpleNamespace(history={"loss": [1.0] * n})) for n in (3, 5)
        ]
        return super().fit(X, y)


def test_stopped_epochs_from_single_network_history(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=lambda model, seed, train_size: SingleHistoryStub(),
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["stopped_epochs"] == [3]


def test_stopped_epochs_one_entry_per_ensemble_member(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=lambda model, seed, train_size: EnsembleHistoryStub(),
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["stopped_epochs"] == [3, 5]


class EmptyEnsembleStub(StubEstimator):
    def fit(self, X, y, sample_weight=None):
        self.classifiers_ = []
        return super().fit(X, y)


def test_empty_ensemble_list_means_no_stopped_epochs_field(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=lambda model, seed, train_size: EmptyEnsembleStub(),
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "stopped_epochs" not in metrics


def test_no_keras_history_means_no_stopped_epochs_field(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "stopped_epochs" not in metrics


class FakeKerasModel:
    def __init__(self) -> None:
        self.saved_to: object = None

    def save(self, path) -> None:
        self.saved_to = path


class FakeSingleKerasEstimator:
    def __init__(self) -> None:
        self.model_ = FakeKerasModel()


class FakeLiteMember:
    def __init__(self) -> None:
        self.model_ = FakeKerasModel()


class FakeEnsembleKerasEstimator:
    def __init__(self, n_members: int = 3) -> None:
        self.classifiers_ = [FakeLiteMember() for _ in range(n_members)]


def test_keras_persist_saves_single_model_as_model_keras(tmp_path):
    estimator = FakeSingleKerasEstimator()
    filename = keras_persist(estimator, tmp_path)
    assert filename == MODEL_KERAS_FILE
    assert estimator.model_.saved_to == tmp_path / MODEL_KERAS_FILE
    assert not (tmp_path / MODEL_FILE).exists()


def test_keras_persist_saves_every_ensemble_member(tmp_path):
    estimator = FakeEnsembleKerasEstimator(n_members=3)
    keras_persist(estimator, tmp_path)
    for i, member in enumerate(estimator.classifiers_):
        assert member.model_.saved_to == tmp_path / f"model_{i}.keras"


def test_persist_model_dispatches_litemv_and_fcnn_to_keras_hook(tmp_path):
    for model in ("litemv", "fcnn"):
        estimator = FakeSingleKerasEstimator()
        persist_model(model, estimator, tmp_path)
        assert estimator.model_.saved_to == tmp_path / MODEL_KERAS_FILE


def test_persist_model_defaults_to_joblib_for_unlisted_models(tmp_path):
    estimator = StubEstimator()
    persist_model("minirocket", estimator, tmp_path)
    assert (tmp_path / MODEL_FILE).exists()
    assert not (tmp_path / MODEL_KERAS_FILE).exists()


def test_tabpfn_dispatch_entries_registered():
    assert "tabpfn_icl" in MODEL_BUILDERS


class ContextAwareStub:
    def __init__(self, context):
        self.context = context

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(np.asarray(X)), dtype=int)

    def predict_proba(self, X):
        return np.full((len(np.asarray(X)), N_CLASSES), 1.0 / N_CLASSES)


def context_aware_factory(model: str, seed: int, train_size: int, context=None) -> ContextAwareStub:
    return ContextAwareStub(context)


def test_build_estimator_threads_context_to_context_aware_builder(tmp_path, monkeypatch):
    def context_builder(seed, train_size, context):
        return ContextAwareStub(context)

    monkeypatch.setitem(MODEL_BUILDERS, "context_stub", context_builder)
    context = CellContext(
        train_size=8, seed=SEED, data_dir=tmp_path / "data", split_dir=tmp_path / "split", local_indices=np.arange(8)
    )
    estimator = build_estimator("context_stub", SEED, 8, context=context)
    assert estimator.context is context


def test_run_cell_threads_context_into_context_aware_estimator_factory(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "tabpfn_stub",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=context_aware_factory,
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["model"] == "tabpfn_stub"


class StubEstimatorWithPersistHook(StubEstimator):
    mode = "icl"

    def persist_cell_model(self, out_dir):
        (out_dir / "context.npz").write_bytes(b"")
        return "context.npz"


def persist_hook_factory(model: str, seed: int, train_size: int) -> StubEstimatorWithPersistHook:
    return StubEstimatorWithPersistHook()


def test_persist_hook_estimator_skips_joblib_and_records_manifest_fields(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=persist_hook_factory,
    )
    assert not (out_dir / MODEL_FILE).exists()
    assert (out_dir / "context.npz").exists()
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["model_artifact"] == "context.npz"
    assert manifest["mode"] == "icl"


class CalibratableStub(ClassifierMixin, BaseEstimator):
    def __init__(self, n_classes: int = N_CLASSES) -> None:
        self.n_classes = n_classes

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def predict_proba(self, X):
        n = len(np.asarray(X))
        rng = np.random.default_rng(0)
        p = rng.random((n, self.n_classes)) + 0.05
        return p / p.sum(axis=1, keepdims=True)


class ValFailingStub(CalibratableStub):
    def __init__(self, n_classes: int = N_CLASSES) -> None:
        super().__init__(n_classes)
        self.proba_calls = 0

    def predict(self, X):
        return np.arange(len(np.asarray(X))) % self.n_classes

    def predict_proba(self, X):
        self.proba_calls += 1
        if self.proba_calls >= 2:
            raise RuntimeError("val predict_proba boom")
        return CalibratableStub.predict_proba(self, X)


def calibratable_factory(model: str, seed: int, train_size: int) -> CalibratableStub:
    return CalibratableStub()


def val_failing_factory(model: str, seed: int, train_size: int) -> ValFailingStub:
    return ValFailingStub()


def write_val(data_dir, val_size: int = 40) -> None:
    per_class = 50
    y = np.concatenate([np.full(per_class, c) for c in range(N_CLASSES)])
    n = len(y)
    X = np.zeros((n, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    point = np.array([f"v{i}" for i in range(n)])
    split_meta = {
        "dataset_name": "synthetic",
        "classes_raw": CLASSES_RAW,
        "priors_global": {str(c): 1.0 / N_CLASSES for c in range(N_CLASSES)},
        "n_samples": n,
    }
    create_axis2_val(X, y, point, split_meta, data_dir, val_size=val_size, seed=SEED, exclude_size=0)


POSTHOC_SCALAR_FIELDS = (
    "posthoc_test_balanced_accuracy",
    "posthoc_test_f1_macro",
    "posthoc_test_f1_weighted",
    "posthoc_test_mcc",
    "posthoc_temperature",
    "posthoc_reference_prior",
    "posthoc_time_s",
)


def test_posthoc_stage_writes_full_schema_and_positive_time(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    record = run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )

    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    for field in POSTHOC_SCALAR_FIELDS:
        assert field in metrics
        assert field in record
    assert metrics["posthoc_time_s"] > 0
    assert len(metrics["posthoc_confusion_matrix"]) == N_CLASSES
    for name in CLASSES_RAW:
        assert f"posthoc_recall_{name}" in metrics
    assert "posthoc_error" not in metrics


def test_posthoc_stage_extends_probas_npz(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )
    with np.load(out_dir / PROBAS_FILE) as d:
        assert set(d.keys()) == {
            "y_proba_test",
            "y_pred_test",
            "y_test",
            "y_proba_val",
            "y_val",
            "y_proba_val_ccv",
            "y_proba_test_ccv",
            "y_proba_test_posthoc",
            "y_pred_test_posthoc",
        }
        n_val = len(d["y_val"])
        assert d["y_proba_val"].shape == (n_val, N_CLASSES)
        assert d["y_proba_val_ccv"].shape == (n_val, N_CLASSES)
        assert d["y_proba_test_ccv"].shape == (12, N_CLASSES)
        assert d["y_proba_test_posthoc"].shape == (12, N_CLASSES)
        assert d["y_pred_test_posthoc"].shape == (12,)


def test_posthoc_error_on_val_predict_leaves_raw_artifacts_and_no_raise(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    record = run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=val_failing_factory,
    )
    for artifact in (METRICS_FILE, PROBAS_FILE, MODEL_FILE, MANIFEST_FILE):
        assert (out_dir / artifact).exists()
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "RuntimeError" in metrics["posthoc_error"]
    assert record["posthoc_error"] == metrics["posthoc_error"]
    for field in POSTHOC_SCALAR_FIELDS:
        assert field not in metrics
    with np.load(out_dir / PROBAS_FILE) as d:
        assert set(d.keys()) == {"y_proba_test", "y_pred_test", "y_test"}


def test_posthoc_savez_failure_leaves_raw_npz_and_strips_posthoc_fields(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)

    real_savez = np.savez_compressed
    calls = {"n": 0}

    def failing_savez(file, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError("disk full during posthoc npz rewrite")
        return real_savez(file, *args, **kwargs)

    monkeypatch.setattr(np, "savez_compressed", failing_savez)
    record = run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )

    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "OSError" in metrics["posthoc_error"]
    assert record["posthoc_error"] == metrics["posthoc_error"]
    for field in POSTHOC_SCALAR_FIELDS:
        assert field not in metrics
        assert field not in record
    assert not any(key.startswith("posthoc_") and key != "posthoc_error" for key in metrics)
    with np.load(out_dir / PROBAS_FILE) as d:
        assert set(d.keys()) == {"y_proba_test", "y_pred_test", "y_test"}
        assert d["y_proba_test"].shape == (12, N_CLASSES)


def test_posthoc_missing_val_records_error_and_cell_stays_ok(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    record = run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "val_creation" in metrics["posthoc_error"]
    assert "FileNotFoundError" in metrics["posthoc_error"]
    assert record["test_f1_macro"] is not None
    for artifact in (METRICS_FILE, PROBAS_FILE, MODEL_FILE, MANIFEST_FILE):
        assert (out_dir / artifact).exists()


def test_posthoc_skipped_for_excluded_model(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=calibratable_factory
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "posthoc_error" not in metrics
    assert not any(key.startswith("posthoc_") for key in metrics)
    with np.load(out_dir / PROBAS_FILE) as d:
        assert {"y_proba_test", "y_pred_test", "y_test"} <= set(d.keys())
        assert not any(key.endswith("_ccv") or key.endswith("_posthoc") for key in d)


def test_metrics_json_is_the_last_artifact_written(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)

    def failing_persist(model, estimator, out_dir):
        raise OSError("disk full while writing the model")

    monkeypatch.setattr(run_cell_module, "persist_model", failing_persist)
    with pytest.raises(OSError):
        run_cell(
            "minirocket",
            8,
            out_dir,
            data_dir=data_dir,
            split_dir=split_dir,
            seed=SEED,
            estimator_factory=stub_factory,
        )

    assert (out_dir / PROBAS_FILE).exists()
    assert not (out_dir / METRICS_FILE).exists()
    assert not (out_dir / MANIFEST_FILE).exists()


def test_no_temporary_files_survive_a_successful_cell(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )
    assert list(out_dir.glob("*.tmp")) == []


def test_no_temporary_files_survive_a_failed_posthoc_stage(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "posthoc_error" in metrics
    assert list(out_dir.glob("*.tmp")) == []


def test_failing_recovery_write_does_not_kill_the_cell(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    real_write = run_cell_module.write_metrics
    calls = {"n": 0}

    def flaky_write(out_dir, record):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_write(out_dir, record)
        raise OSError("disk full")

    monkeypatch.setattr(run_cell_module, "write_metrics", flaky_write)
    record = run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )

    assert record["test_f1_macro"] is not None
    assert (out_dir / METRICS_FILE).exists()


def test_peak_memory_is_measured_after_the_posthoc_stage(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    readings = iter([100.0, 700.0])
    monkeypatch.setattr(run_cell_module, "peak_ram_mb", lambda: next(readings, 700.0))

    record = run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )

    assert record["peak_ram_mb"] == 700.0
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["peak_ram_mb"] == 700.0


def test_peak_memory_survives_a_cell_whose_posthoc_never_ran(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    monkeypatch.setattr(run_cell_module, "peak_ram_mb", lambda: 42.0)
    record = run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    assert record["peak_ram_mb"] == 42.0


def test_vram_reports_allocated_and_reserved(monkeypatch):
    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def max_memory_allocated():
            return 256 * 1024 * 1024

        @staticmethod
        def max_memory_reserved():
            return 512 * 1024 * 1024

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=FakeCuda()))
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    assert run_cell_module.peak_vram_mb() == pytest.approx(256.0)
    assert run_cell_module.peak_vram_reserved_mb() == pytest.approx(512.0)


def test_vram_is_empty_not_zero_for_a_cell_that_never_touched_the_gpu(monkeypatch):

    class IdleCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def max_memory_allocated():
            return 0

        @staticmethod
        def max_memory_reserved():
            return 0

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=IdleCuda()))
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    assert run_cell_module.peak_vram_mb() is None
    assert run_cell_module.peak_vram_reserved_mb() is None


def test_container_cell_still_reads_the_tensorflow_counter(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    fake_tf = types.SimpleNamespace(
        config=types.SimpleNamespace(
            experimental=types.SimpleNamespace(get_memory_info=lambda _: {"peak": 128 * 1024 * 1024})
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    assert run_cell_module.peak_vram_mb() == pytest.approx(128.0)


def test_train_confusion_matrix_is_recorded(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    record = run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    matrix = record["train_confusion_matrix"]
    assert len(matrix) == N_CLASSES
    assert all(len(row) == N_CLASSES for row in matrix)
    assert sum(sum(row) for row in matrix) == record["n_train"]


def test_manifest_records_the_feature_width(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert "n_features_in" in manifest
    assert "feature_names" in manifest


def test_manifest_feature_fields_are_empty_for_a_curve_only_estimator(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["n_features_in"] is None
    assert manifest["feature_names"] is None


class TabularStub(StubEstimator):
    def fit(self, X, y, sample_weight=None):
        super().fit(X, y)
        self.n_features_in_ = 186
        self.feature_names_in_ = np.array(["a", "b", "c"])
        return self


def tabular_factory(model: str, seed: int, train_size: int) -> TabularStub:
    return TabularStub()


def test_manifest_feature_fields_come_from_the_estimator_when_it_has_them(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=tabular_factory,
    )
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["n_features_in"] == 186
    assert manifest["feature_names"] == ["a", "b", "c"]


def test_excluded_model_still_stores_validation_probabilities(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=calibratable_factory
    )
    with np.load(out_dir / PROBAS_FILE) as d:
        assert "y_proba_val" in d
        assert "y_val" in d
        assert d["y_proba_val"].shape[0] == d["y_val"].shape[0]
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert not any(key.startswith("posthoc_") for key in metrics)


def test_missing_val_does_not_fail_an_excluded_model(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    record = run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=calibratable_factory
    )
    assert record["test_f1_macro"] is not None
    with np.load(out_dir / PROBAS_FILE) as d:
        assert "y_proba_val" not in d


def test_extra_arrays_are_appended_after_the_raw_contract_is_complete(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    seen: list[bool] = []

    real_collect = run_cell_module.collect_extra_arrays

    def observing_collect(model, estimator, X_test, data_dir):
        seen.append((out_dir / METRICS_FILE).exists() and (out_dir / PROBAS_FILE).exists())
        return real_collect(model, estimator, X_test, data_dir)

    monkeypatch.setattr(run_cell_module, "collect_extra_arrays", observing_collect)
    run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=calibratable_factory
    )

    assert seen == [True]
    with np.load(out_dir / PROBAS_FILE) as d:
        assert "y_proba_val" in d


def test_excluded_model_memory_covers_the_extra_stage(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)
    readings = iter([100.0, 900.0])
    monkeypatch.setattr(run_cell_module, "peak_ram_mb", lambda: next(readings, 900.0))

    record = run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=calibratable_factory
    )

    assert record["peak_ram_mb"] == 900.0
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["peak_ram_mb"] == 900.0


def test_tensorflow_zero_peak_is_empty_not_zero(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    fake_tf = types.SimpleNamespace(
        config=types.SimpleNamespace(experimental=types.SimpleNamespace(get_memory_info=lambda _: {"peak": 0}))
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    assert run_cell_module.peak_vram_mb() is None


def test_non_serialisable_field_does_not_fail_a_finished_cell(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)

    calls = {"n": 0}
    real_record = run_cell_module.record_peak_memory

    def poison_on_second_reading(record):
        calls["n"] += 1
        real_record(record)
        if calls["n"] == 2:
            record["peak_ram_mb"] = object()

    monkeypatch.setattr(run_cell_module, "record_peak_memory", poison_on_second_reading)
    record = run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=stub_factory
    )

    assert record["test_f1_macro"] is not None
    assert (out_dir / METRICS_FILE).exists()


def test_failed_posthoc_still_leaves_validation_probabilities(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)

    def failing_posthoc(*args, **kwargs):
        raise RuntimeError("calibration blew up")

    monkeypatch.setattr(run_cell_module, "compute_posthoc", failing_posthoc)
    run_cell(
        "minirocket",
        8,
        out_dir,
        data_dir=data_dir,
        split_dir=split_dir,
        seed=SEED,
        estimator_factory=calibratable_factory,
    )

    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert "posthoc_error" in metrics
    with np.load(out_dir / PROBAS_FILE) as d:
        assert "y_proba_val" in d
        assert "y_proba_val_ccv" not in d


def test_failing_extra_append_does_not_kill_a_finished_cell(tmp_path, monkeypatch):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_val(data_dir)

    def failing_append(out_dir, raw_arrays, extra):
        raise OSError("disk full")

    monkeypatch.setattr(run_cell_module, "append_probas", failing_append)
    record = run_cell(
        "hybrid", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED, estimator_factory=calibratable_factory
    )

    assert record["test_f1_macro"] is not None
    with np.load(out_dir / PROBAS_FILE) as d:
        assert {"y_proba_test", "y_pred_test", "y_test"} <= set(d.keys())


def write_meta_tables(split_dir, n_train: int, n_test: int) -> None:
    import pandas as pd

    split_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"point": [f"p{i % 3}" for i in range(n_train)], "defect_group": ["OK"] * n_train}).to_parquet(
        split_dir / "train_meta.parquet"
    )
    pd.DataFrame({"point": [f"p{i % 3}" for i in range(n_test)], "defect_group": ["OK"] * n_test}).to_parquet(
        split_dir / "test_meta.parquet"
    )


@pytest.mark.parametrize("model", ["baseline_majority", "baseline_point"])
def test_baseline_runs_through_the_full_cell_contract(tmp_path, model):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_meta_tables(split_dir, n_train=8, n_test=12)

    record = run_cell(model, 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED)

    for artifact in (METRICS_FILE, PROBAS_FILE, MODEL_FILE, MANIFEST_FILE):
        assert (out_dir / artifact).exists()
    assert record["model"] == model
    assert record["test_f1_macro"] is not None
    assert len(record["confusion_matrix"]) == N_CLASSES
    metrics = json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert not any(key.startswith("posthoc_") for key in metrics)


def test_majority_baseline_cell_predicts_one_class_only(tmp_path):
    data_dir, split_dir, out_dir = prepare(tmp_path)
    write_meta_tables(split_dir, n_train=8, n_test=12)

    run_cell("baseline_majority", 8, out_dir, data_dir=data_dir, split_dir=split_dir, seed=SEED)

    with np.load(out_dir / PROBAS_FILE) as d:
        assert len(np.unique(d["y_pred_test"])) == 1


def test_every_metadata_placing_line_has_a_val_hook():
    from axes.axis2_architecture_scaling.core.baseline_cell import PointLookupCellEstimator
    from axes.axis2_architecture_scaling.core.hybrid_cell import HybridCellEstimator
    from axes.axis2_architecture_scaling.core.tabpfn_cell import TabPFNCellEstimator

    context_aware = {name for name, builder in MODEL_BUILDERS.items() if accepts_context(builder)}
    assert context_aware == {"tabpfn_icl", "hybrid", "baseline_point"}

    estimator_of = {
        "tabpfn_icl": TabPFNCellEstimator,
        "hybrid": HybridCellEstimator,
        "baseline_point": PointLookupCellEstimator,
    }
    for name in context_aware & set(POSTHOC_EXCLUDED_MODELS):
        assert hasattr(estimator_of[name], "predict_proba_val")


def test_validation_probabilities_rejects_a_wrong_sided_result(tmp_path, monkeypatch):

    class WrongSided:
        def predict_proba(self, X):
            return np.zeros((len(X) * 3, 4))

    monkeypatch.setattr(
        "lib.splits.axis2.val_creation.load_axis2_val",
        lambda data_dir: (np.zeros((5, 3, 8)), np.arange(5) % 4, None, np.arange(5)),
    )
    with pytest.raises(ValueError, match="wrong side scored"):
        validation_probabilities(WrongSided(), tmp_path)


def zero_cases(n: int) -> np.ndarray:
    return np.zeros((n, CHANNELS, SERIES_LENGTH), dtype=np.float32)


def test_both_baselines_are_registered_as_cell_lines():
    for name in BASELINE_MODELS:
        assert name in MODEL_BUILDERS
        assert name in LAUNCH_SPECS
        assert name in DEFAULT_MODELS
        assert name in POSTHOC_EXCLUDED_MODELS


def test_default_models_cover_every_comparison_line_and_both_floors():
    model_lines = {"minirocket", "quant", "litemv", "fcnn", "hybrid", "tabpfn_icl"}
    assert set(DEFAULT_MODELS) == model_lines | set(BASELINE_MODELS)


def test_majority_floor_takes_the_curve_tensor_unchanged():
    model = MODEL_BUILDERS["baseline_majority"](SEED, 10).fit(zero_cases(4), np.array([0, 2, 2, 3]))

    assert list(model.predict(zero_cases(2))) == [2, 2]
    assert model.predict_proba(zero_cases(2)).shape == (2, 3)
