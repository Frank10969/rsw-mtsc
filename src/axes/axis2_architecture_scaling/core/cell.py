"""Single axis 2 cell: fit one model at one train size, write outputs."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
)

from axes.axis1_preprocessing.core.pipelines import make_estimator
from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.cell_layout import (
    MANIFEST_FILE,
    MODEL_FILE,
    MODEL_KERAS_FILE,
    PROBAS_FILE,
    load_frozen_test,
)
from axes.axis2_architecture_scaling.core.hybrid_cell import build_hybrid
from axes.axis2_architecture_scaling.core.model_groups import POSTHOC_EXCLUDED_MODELS
from axes.axis2_architecture_scaling.core.point_majority_cell import PointMajorityCellEstimator
from axes.axis2_architecture_scaling.core.tabpfn_cell import build_tabpfn_icl
from axes.system_info import (
    MANIFEST_PACKAGES,
    git_revision,
    package_versions,
    peak_ram_mb,
    peak_vram_mb,
    peak_vram_reserved_mb,
)
from lib import paths
from lib.constants import RANDOM_STATE
from lib.evaluation.seed_metrics import pipeline_metrics
from lib.imbalance import apply_ccv_p2p, fit_ccv_p2p
from lib.io import write_metrics, write_text_atomic
from lib.logging_setup import configure_root, get_logger
from lib.splits.axis2.subsample_creation import (
    axis2_output_dir,
    load_axis2_subsample,
)
from lib.splits.split_bundle import frozen_split_dir
from models.fcnn.models import build_fcnn
from models.litemv.models import build_litemv
from models.quant.pasting import DEFAULT_PASTING_BATCH_ROWS as QUANT_PASTING_BATCH_ROWS

logger = get_logger(__name__)

POSTHOC_ERROR_MAXLEN = 500


def build_minirocket(seed: int, train_size: int) -> Any:
    """Build the MiniRocket estimator."""
    return make_estimator("minirocket", seed)


def build_quant(seed: int, train_size: int) -> Any:
    """Build the GPU QUANT estimator with batched pasting."""
    return make_estimator("quant", seed, use_gpu=True, pasting_batch_rows=QUANT_PASTING_BATCH_ROWS)


def build_litemv_cell(seed: int, train_size: int) -> Any:
    """Build the LITEMV network."""
    return build_litemv(seed)


def build_fcnn_cell(seed: int, train_size: int) -> Any:
    """Build the FCNN network."""
    return build_fcnn(seed)


def build_majority_baseline(seed: int, train_size: int) -> DummyClassifier:
    """Build the majority-class baseline."""
    return DummyClassifier(strategy="most_frequent")


def build_point_baseline(seed: int, train_size: int, context: CellContext) -> PointMajorityCellEstimator:
    """Build the point-majority baseline on the cell context."""
    return PointMajorityCellEstimator(context)


MODEL_BUILDERS: dict[str, Callable[..., Any]] = {
    "minirocket": build_minirocket,
    "quant": build_quant,
    "litemv": build_litemv_cell,
    "fcnn": build_fcnn_cell,
    "tabpfn_icl": build_tabpfn_icl,
    "hybrid": build_hybrid,
    "baseline_majority": build_majority_baseline,
    "baseline_point": build_point_baseline,
}


def accepts_context(factory: Callable[..., Any]) -> bool:
    """Return whether a factory takes a ``context`` keyword."""
    return "context" in inspect.signature(factory).parameters


def build_estimator(model: str, seed: int, train_size: int, context: CellContext | None = None) -> Any:
    """Build the unfitted estimator registered under a model name.

    Parameters
    ----------
    model : str
        Key of ``MODEL_BUILDERS``.
    seed : int
        Random seed passed to the builder.
    train_size : int
        Size of the training subsample.
    context : CellContext, default=None
        Cell context, passed only to builders that accept it.

    Returns
    -------
    estimator : object
        Unfitted estimator with ``fit``, ``predict`` and ``predict_proba``.
    """
    builder = MODEL_BUILDERS.get(model)
    if builder is None:
        raise ValueError(f"unknown model {model!r}: {sorted(MODEL_BUILDERS)}")
    if accepts_context(builder):
        return builder(seed, train_size, context=context)
    return builder(seed, train_size)


def call_estimator_factory(
    estimator_factory: Callable[..., Any], model: str, seed: int, train_size: int, context: CellContext
) -> Any:
    """Call a factory, passing ``context`` only if it accepts one."""
    if accepts_context(estimator_factory):
        return estimator_factory(model, seed, train_size, context=context)
    return estimator_factory(model, seed, train_size)


def build_manifest(
    model: str,
    train_size: int,
    seed: int,
    n_train: int,
    n_test: int,
    data_dir: Path,
    split_dir: Path,
) -> dict[str, Any]:
    """Return the provenance manifest of one cell.

    Parameters
    ----------
    model : str
        Model name.
    train_size : int
        Size of the training subsample.
    seed : int
        Random seed of the cell.
    n_train, n_test : int
        Number of training and test cases.
    data_dir : Path
        Subsample root.
    split_dir : Path
        Frozen split bundle directory.

    Returns
    -------
    manifest : dict
        Cell identity, Python and package versions, git revision and UTC timestamp. Both directories are
        stored relative to the data root.
    """
    cell_config = {
        "model": model,
        "train_size": int(train_size),
        "seed": int(seed),
        "n_train": int(n_train),
        "n_test": int(n_test),
    }
    return {
        "cell": f"{model}@{train_size}",
        "model": model,
        "train_size": int(train_size),
        "seed": int(seed),
        "cell_config": cell_config,
        "python_version": platform.python_version(),
        "packages": package_versions(MANIFEST_PACKAGES),
        "split_dir": os.path.relpath(split_dir, paths.data_dir()),
        "data_dir": os.path.relpath(data_dir, paths.data_dir()),
        **git_revision(),
        "timestamp": datetime.now(UTC).isoformat(),
    }


def joblib_persist(estimator: Any, out_dir: Path) -> str | list[str]:
    """Dump the estimator with joblib and return the file name."""
    joblib.dump(estimator, out_dir / MODEL_FILE)
    return MODEL_FILE


def keras_persist(estimator: Any, out_dir: Path) -> str | list[str]:
    """Save the Keras network or networks and return the file name or names.

    An estimator with ``classifiers_`` is an ensemble. Each member is saved to its own file with an index suffix.
    """
    members = getattr(estimator, "classifiers_", None)
    if members is None:
        estimator.model_.save(out_dir / MODEL_KERAS_FILE)
        return MODEL_KERAS_FILE
    stem, suffix = MODEL_KERAS_FILE.rsplit(".", 1)
    names = []
    for i, member in enumerate(members):
        names.append(f"{stem}_{i}.{suffix}")
        member.model_.save(out_dir / names[-1])
    return names


MODEL_PERSIST: dict[str, Callable[[Any, Path], str | list[str]]] = {
    "litemv": keras_persist,
    "fcnn": keras_persist,
}


def persist_model(model: str, estimator: Any, out_dir: Path) -> str | list[str]:
    """Persist a fitted estimator and return the artifact file name or names.

    The estimator's own ``persist_cell_model`` hook takes precedence, then the model-specific persister from
    ``MODEL_PERSIST``, then joblib.
    """
    persist_hook = getattr(estimator, "persist_cell_model", None)
    if callable(persist_hook):
        return persist_hook(out_dir)
    persist_fn = MODEL_PERSIST.get(model, joblib_persist)
    return persist_fn(estimator, out_dir)


def calibration_temperature(calibrator: Any) -> float | None:
    """Return the calibrator's ``beta_``, the inverse temperature 1/T, or None."""
    try:
        return float(calibrator.calibrated_classifiers_[0].calibrators[0].beta_)
    except (AttributeError, IndexError, TypeError, ValueError):
        logger.info("posthoc_temperature unavailable")
        return None


def compute_posthoc(
    estimator: Any, X_test: np.ndarray, y_test: np.ndarray, classes_raw: np.ndarray, data_dir: Path
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Score the test set after validation calibration and prior shift.

    Parameters
    ----------
    estimator : object
        Fitted estimator with ``predict_proba``.
    X_test : ndarray of shape (n_test, n_channels, n_timepoints)
        Test cases.
    y_test : ndarray of shape (n_test,)
        Encoded test labels.
    classes_raw : ndarray of shape (n_classes,)
        Class names in label-code order.
    data_dir : Path
        Subsample root that holds the validation set.

    Returns
    -------
    fields : dict
        ``posthoc_*`` metrics, per-class recall, inverse calibration temperature (sklearn ``beta_``),
        reference prior and runtime.
    arrays : dict of str to ndarray
        Validation and test probabilities before and after each step, plus post-hoc test predictions.

    Notes
    -----
    Temperature scaling of the frozen estimator is fitted on the validation set only, so test data never
    reach the calibrator or the reference prior. The mean calibrated
    validation probability is the reference prior. Test probabilities are divided by it and renormalized.
    """
    from lib.splits.axis2.val_creation import load_axis2_val

    start = time.perf_counter()
    X_val, y_val = load_axis2_val(data_dir)[:2]
    y_proba_val = estimator.predict_proba(X_val)
    fitted = fit_ccv_p2p(estimator, X_val, y_val)
    applied = apply_ccv_p2p(fitted, X_test)
    y_proba_val_ccv = fitted.val_ccv_probas
    y_proba_test_ccv = applied.ccv_probas
    y_proba_test_posthoc = applied.probas
    y_pred_test_posthoc = applied.predictions

    labels = np.arange(len(classes_raw))
    per_class_recall = recall_score(y_test, y_pred_test_posthoc, labels=labels, average=None, zero_division=0)
    fields: dict[str, Any] = {
        "posthoc_test_balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred_test_posthoc)),
        "posthoc_test_f1_macro": float(f1_score(y_test, y_pred_test_posthoc, average="macro", zero_division=0)),
        "posthoc_test_f1_weighted": float(f1_score(y_test, y_pred_test_posthoc, average="weighted", zero_division=0)),
        "posthoc_test_mcc": float(matthews_corrcoef(y_test, y_pred_test_posthoc)),
        "posthoc_confusion_matrix": confusion_matrix(y_test, y_pred_test_posthoc, labels=labels).tolist(),
    }
    for name, value in zip(classes_raw, per_class_recall):
        fields[f"posthoc_recall_{name}"] = float(value)
    fields["posthoc_temperature"] = calibration_temperature(fitted.calibrator)
    fields["posthoc_reference_prior"] = [float(v) for v in fitted.reference]
    fields["posthoc_time_s"] = time.perf_counter() - start

    arrays = {
        "y_proba_val": y_proba_val,
        "y_val": y_val,
        "y_proba_val_ccv": y_proba_val_ccv,
        "y_proba_test_ccv": y_proba_test_ccv,
        "y_proba_test_posthoc": y_proba_test_posthoc,
        "y_pred_test_posthoc": y_pred_test_posthoc,
    }
    return fields, arrays


def estimator_feature_identity(estimator: Any) -> dict[str, Any]:
    """Return input width and feature names if the estimator records them."""
    width = getattr(estimator, "n_features_in_", None)
    names = getattr(estimator, "feature_names_in_", None)
    return {
        "n_features_in": int(width) if width is not None else None,
        "feature_names": [str(name) for name in names] if names is not None else None,
    }


def collect_extra_arrays(model: str, estimator: Any, X_test: np.ndarray) -> dict[str, np.ndarray]:
    """Return the estimator's extra test arrays, empty without hook or on failure."""
    extra: dict[str, np.ndarray] = {}
    hook = getattr(estimator, "cell_extra_arrays", None)
    if callable(hook):
        try:
            extra.update(hook(X_test))
        except Exception as exc:
            logger.warning("Estimator extra arrays failed for %s: %s", model, exc)
    return extra


def append_probas(out_dir: Path, raw_arrays: dict[str, np.ndarray], extra: dict[str, np.ndarray]) -> None:
    """Rewrite the probability archive atomically with extra arrays added."""
    tmp_probas = out_dir / f"{PROBAS_FILE}.tmp"
    try:
        with open(tmp_probas, "wb") as probas_file:
            np.savez_compressed(probas_file, **raw_arrays, **extra)
        os.replace(tmp_probas, out_dir / PROBAS_FILE)
    finally:
        tmp_probas.unlink(missing_ok=True)


def record_peak_memory(record: dict[str, Any]) -> None:
    """Update peak RAM and VRAM fields in place, keeping the larger value."""
    readings = {
        "peak_ram_mb": peak_ram_mb(),
        "peak_vram_mb": peak_vram_mb(),
        "peak_vram_reserved_mb": peak_vram_reserved_mb(),
    }
    for key, value in readings.items():
        previous = record.get(key)
        if previous is None or (value is not None and value > previous):
            record[key] = value


def stopped_epochs(estimator: Any) -> list[int] | None:
    """Return trained epochs per network, or None without a loss history."""
    members = getattr(estimator, "classifiers_", None)
    networks = members if members is not None else [estimator]
    counts = []
    for network in networks:
        keras_history = getattr(network, "history", None)
        history = getattr(keras_history, "history", None)
        losses = history.get("loss") if isinstance(history, dict) else None
        if not losses:
            return None
        counts.append(len(losses))
    return counts or None


def fit_and_score(
    model: str,
    context: CellContext,
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes_raw: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit the estimator, predict train and test, and return raw metrics.

    Parameters
    ----------
    model : str
        Model name.
    context : CellContext
        Context of the cell.
    estimator : object
        Unfitted estimator.
    X_train : ndarray of shape (n_train, n_channels, n_timepoints)
        Training cases.
    y_train : ndarray of shape (n_train,)
        Encoded training labels.
    X_test : ndarray of shape (n_test, n_channels, n_timepoints)
        Test cases.
    y_test : ndarray of shape (n_test,)
        Encoded test labels.
    classes_raw : ndarray of shape (n_classes,)
        Class names in label-code order.

    Returns
    -------
    record : dict
        Metrics, confusion matrices, timings, peak memory and cell identity.
    raw_arrays : dict of str to ndarray
        ``y_proba_test``, ``y_pred_test`` and ``y_test``.
    """
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_time_s = time.perf_counter() - start

    y_pred_train = estimator.predict(X_train)
    predict_start = time.perf_counter()
    y_pred_test = estimator.predict(X_test)
    y_proba_test = estimator.predict_proba(X_test)
    predict_time_s = time.perf_counter() - predict_start

    labels = np.arange(len(classes_raw))
    record = pipeline_metrics(model, y_train, y_pred_train, y_test, y_pred_test, y_proba_test, classes_raw)
    record["train_confusion_matrix"] = confusion_matrix(y_train, y_pred_train, labels=labels).tolist()
    record["test_balanced_accuracy"] = float(balanced_accuracy_score(y_test, y_pred_test))
    record["train_time_s"] = train_time_s
    record["predict_time_s"] = predict_time_s
    record_peak_memory(record)
    record["model"] = model
    record["train_size"] = int(context.train_size)
    record["seed"] = int(context.seed)
    record["n_train"] = len(y_train)
    record["n_test"] = len(y_test)
    epochs_per_network = stopped_epochs(estimator)
    if epochs_per_network is not None:
        record["stopped_epochs"] = epochs_per_network
    raw_arrays = {"y_proba_test": y_proba_test, "y_pred_test": y_pred_test, "y_test": y_test}
    return record, raw_arrays


def write_raw_outputs(
    model: str,
    context: CellContext,
    estimator: Any,
    record: dict[str, Any],
    raw_arrays: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    """Write probabilities, model artifact, manifest and metrics of a cell.

    Parameters
    ----------
    model : str
        Model name.
    context : CellContext
        Context of the cell.
    estimator : object
        Fitted estimator.
    record : dict
        Metrics from ``fit_and_score``.
    raw_arrays : dict of str to ndarray
        Arrays saved to the probability archive.
    out_dir : Path
        Cell output directory, created if missing.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / PROBAS_FILE, **raw_arrays)
    artifact_name = persist_model(model, estimator, out_dir)
    manifest = build_manifest(
        model,
        context.train_size,
        context.seed,
        record["n_train"],
        record["n_test"],
        context.data_dir,
        context.split_dir,
    )
    manifest["model_artifact"] = artifact_name
    manifest.update(estimator_feature_identity(estimator))
    mode = getattr(estimator, "mode", None)
    if mode is not None:
        manifest["mode"] = mode
    write_text_atomic(out_dir / MANIFEST_FILE, json.dumps(manifest, indent=2))
    write_metrics(out_dir, record)


def extend_outputs(
    model: str,
    context: CellContext,
    estimator: Any,
    record: dict[str, Any],
    raw_arrays: dict[str, np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes_raw: np.ndarray,
    out_dir: Path,
) -> None:
    """Add extra arrays and post-hoc metrics, then rewrite the metrics file.

    Parameters
    ----------
    model : str
        Model name. Models in ``POSTHOC_EXCLUDED_MODELS`` skip the post-hoc stage.
    context : CellContext
        Context of the cell.
    estimator : object
        Fitted estimator.
    record : dict
        Metrics record, updated in place.
    raw_arrays : dict of str to ndarray
        Arrays already in the probability archive.
    X_test : ndarray of shape (n_test, n_channels, n_timepoints)
        Test cases.
    y_test : ndarray of shape (n_test,)
        Encoded test labels.
    classes_raw : ndarray of shape (n_classes,)
        Class names in label-code order.
    out_dir : Path
        Cell output directory.

    Notes
    -----
    Every step only logs a warning on failure, so the raw outputs stay valid. A failed post-hoc stage leaves
    ``posthoc_error`` instead of partial ``posthoc_*`` fields.
    """
    extra_arrays = collect_extra_arrays(model, estimator, X_test)
    if extra_arrays:
        try:
            append_probas(out_dir, raw_arrays, extra_arrays)
        except Exception as exc:
            extra_arrays = {}
            logger.warning("extra arrays append failed %s@%d: %s", model, context.train_size, exc)

    if model not in POSTHOC_EXCLUDED_MODELS:
        try:
            fields, arrays = compute_posthoc(estimator, X_test, y_test, classes_raw, context.data_dir)
            record.update(fields)
            append_probas(out_dir, raw_arrays, {**extra_arrays, **arrays})
            logger.info("Posthoc CCV+p2p stage %s@%d ok (%.2fs)", model, context.train_size, fields["posthoc_time_s"])
        except Exception as exc:
            # Drop partial post-hoc fields so only the error remains.
            for key in [k for k in record if k.startswith("posthoc_") and k != "posthoc_error"]:
                del record[key]
            record["posthoc_error"] = f"{type(exc).__name__}: {exc}"[:POSTHOC_ERROR_MAXLEN]
            logger.warning("Posthoc stage failed for %s@%d: %s", model, context.train_size, record["posthoc_error"])

    record_peak_memory(record)
    try:
        write_metrics(out_dir, record)
    except Exception as write_exc:
        logger.warning("metrics rewrite failed %s@%d: %s", model, context.train_size, write_exc)


def run_cell(
    model: str,
    train_size: int,
    out_dir: str | Path,
    data_dir: str | Path | None = None,
    split_dir: str | Path | None = None,
    seed: int = RANDOM_STATE,
    estimator_factory: Callable[..., Any] = build_estimator,
) -> dict[str, Any]:
    """Fit, score and persist one model at one train size.

    Parameters
    ----------
    model : str
        Key of ``MODEL_BUILDERS``.
    train_size : int
        Size of the frozen training subsample.
    out_dir : str or Path
        Cell output directory.
    data_dir : str or Path, default=None
        Subsample root. None uses the default axis 2 data directory.
    split_dir : str or Path, default=None
        Frozen split bundle. None uses the default split directory.
    seed : int, default=RANDOM_STATE
        Random seed.
    estimator_factory : callable, default=build_estimator
        Called as ``(model, seed, train_size)``, plus ``context`` if it accepts that keyword.

    Returns
    -------
    record : dict
        Final metrics record, as written to the metrics file.

    Notes
    -----
    The raw fit and test prediction come first, and their outputs are written before the post-hoc
    stage runs, so a failed or slow post-hoc stage leaves valid raw outputs.
    """
    data_dir = axis2_output_dir() if data_dir is None else Path(data_dir)
    split_dir = frozen_split_dir() if split_dir is None else Path(split_dir)
    out_dir = Path(out_dir)

    X_train, y_train, _, local_indices = load_axis2_subsample(train_size, output_dir=data_dir)
    X_test, y_test, classes_raw = load_frozen_test(split_dir)

    context = CellContext(
        train_size=train_size, seed=seed, data_dir=data_dir, split_dir=split_dir, local_indices=local_indices
    )
    estimator = call_estimator_factory(estimator_factory, model, seed, train_size, context)
    record, raw_arrays = fit_and_score(model, context, estimator, X_train, y_train, X_test, y_test, classes_raw)
    write_raw_outputs(model, context, estimator, record, raw_arrays, out_dir)
    extend_outputs(model, context, estimator, record, raw_arrays, X_test, y_test, classes_raw, out_dir)

    logger.info(
        "Wrote cell outputs %s@%d to %s (train_time_s=%.2f)", model, train_size, out_dir, record["train_time_s"]
    )
    return record


def main(argv: list[str] | None = None) -> None:
    """Run one cell from the command line."""
    parser = argparse.ArgumentParser(description="Axis 2 cell (one model x one train size).")
    parser.add_argument("--model", required=True, help=f"Model name; one of {sorted(MODEL_BUILDERS)}.")
    parser.add_argument("--train-size", type=int, required=True, help="Frozen subsample size.")
    parser.add_argument(
        "--out-dir", required=True, help="Cell output dir (metrics.json, probas.npz, model, manifest)."
    )
    parser.add_argument("--data-dir", default=None, help="Subsample root (default <DATA_DIR>/axis2_scaling).")
    parser.add_argument("--split-dir", default=None, help="Frozen split bundle dir (default <DATA_DIR>/frozen_split).")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Seed (default lib.constants.RANDOM_STATE).")
    args = parser.parse_args(argv)
    configure_root()

    record = run_cell(
        args.model, args.train_size, args.out_dir, data_dir=args.data_dir, split_dir=args.split_dir, seed=args.seed
    )
    logger.info(
        "cell %s@%d: test_f1_macro=%.4f test_balanced_accuracy=%.4f train_time_s=%.1f",
        args.model,
        args.train_size,
        record["test_f1_macro"],
        record["test_balanced_accuracy"],
        record["train_time_s"],
    )


if __name__ == "__main__":
    main()
