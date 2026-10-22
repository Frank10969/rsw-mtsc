from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from axes.axis2_architecture_scaling.core.cell import peak_vram_mb, peak_vram_reserved_mb
from axes.axis2_architecture_scaling.core.model_groups import BASELINE_MODELS
from axes.axis2_architecture_scaling.core.tabpfn_cell import (
    catch22_test_cache_path,
    catch22_train_cache_path,
    to_tabpfn_numeric,
)
from axes.axis3_heterogeneity.core import baseline_arm
from axes.axis3_heterogeneity.core.artifact_layout import TRAIN_BLOCK_KEY
from axes.axis3_heterogeneity.core.base_features import (
    FEATURE_SPACE_CATCH22,
    assert_numeric_frame,
    assert_shared_feature_space,
    build_features,
    encode_labels,
    get_or_extract_catch22_split,
    read_metadata_frame,
    shared_encoding,
    to_global_proba,
)
from axes.axis3_heterogeneity.core.training_base_io import (
    DHI_ID,
    DLO_PREFIX,
    DM_PREFIX,
    TABPFN_ESTIMATOR,
    TrainingBase,
    base_split_path,
    build_training_base_manifest,
    class_counts,
    confusion_metrics,
    predictions_frame,
    select_side_rows,
    training_base_id,
    write_training_base_artifacts,
)
from axes.system_info import peak_ram_mb
from lib import paths
from lib.constants import RANDOM_STATE, SAMPLE_ID_COLUMN
from lib.feature_extraction import catch22_cache_dir
from lib.logging_setup import get_logger
from lib.splits.axis3 import (
    CRITICAL_ERROR_LABEL,
    DEFECT_GROUP_COL,
    FOUR_CLASSES,
    GLOBAL_CUT,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    MATERIAL_GROUPS,
    TEST_LABEL,
    THICKNESS_LABELS,
    TRAIN_LABEL,
)

logger = get_logger(__name__)

RESULTS_SUBDIR = Path("axes") / "axis3"
RUN_DIR_PREFIX = "heterogeneity_"
NO_CE_TAG = "no_ce"

BASELINE_ALL_CLASSES_ERROR = "baselines need all four classes"


def parse_training_base_id(text: str) -> TrainingBase:
    if text == DHI_ID:
        return TrainingBase(LEVEL_DHI)
    parts = text.split("_")
    if parts[0] == DM_PREFIX and "_".join(parts[1:]) in MATERIAL_GROUPS:
        return TrainingBase(LEVEL_DM, "_".join(parts[1:]))
    if parts[0] == DLO_PREFIX and "_".join(parts[1:-1]) in MATERIAL_GROUPS and parts[-1] in THICKNESS_LABELS:
        return TrainingBase(LEVEL_DLO, "_".join(parts[1:-1]), parts[-1])
    raise ValueError(f"unknown training base {text!r}: {[training_base_id(b) for b in all_bases()]}")


def all_bases() -> list[TrainingBase]:
    return [
        TrainingBase(LEVEL_DHI),
        *[TrainingBase(LEVEL_DM, material) for material in MATERIAL_GROUPS],
        *[TrainingBase(LEVEL_DLO, material, tbin) for material in MATERIAL_GROUPS for tbin in THICKNESS_LABELS],
    ]


def classes_after_drop(dropped: Sequence[str] | None) -> tuple[str, ...]:
    dropped_set = set(dropped or ())
    unknown = sorted(dropped_set - set(FOUR_CLASSES))
    if unknown:
        raise ValueError(f"unknown classes {unknown}: {FOUR_CLASSES}")
    remaining = tuple(name for name in FOUR_CLASSES if name not in dropped_set)
    if not remaining:
        raise ValueError("no class left")
    return remaining


def run_dir_tag(classes: Sequence[str]) -> str:
    dropped = [name for name in FOUR_CLASSES if name not in classes]
    if not dropped:
        return ""
    if dropped == [CRITICAL_ERROR_LABEL]:
        return NO_CE_TAG
    return "no_" + "_".join(name.lower().replace(" ", "_") for name in dropped)


def run_dir_suffix(estimator: str = TABPFN_ESTIMATOR, classes: Sequence[str] = tuple(FOUR_CLASSES)) -> str:
    tag = estimator if estimator != TABPFN_ESTIMATOR else run_dir_tag(classes)
    return f"{tag}_" if tag else ""


def assert_baseline_classes(estimator: str, classes: Sequence[str]) -> None:
    if estimator in BASELINE_MODELS and tuple(classes) != tuple(FOUR_CLASSES):
        raise ValueError(BASELINE_ALL_CLASSES_ERROR)


def catch22_cache_path(
    base: TrainingBase,
    split: str,
    n_rows: int,
    subsampled: bool,
    seed: int,
    cut: str,
    ids_digest: str | None = None,
) -> Path:
    level_dir = base_split_path(base, split, cut).parent
    cache_dir = catch22_cache_dir(level_dir)
    tag = "_".join(part for part in (base.material, base.thickness_bin) if part)
    prefix = f"catch22_{tag}_" if tag else "catch22_"
    if subsampled:
        fingerprint = f"_ids{ids_digest}" if ids_digest else ""
        return cache_dir / f"{prefix}{split}_n{n_rows}_seed{seed}{fingerprint}.npz"
    if base.level == LEVEL_DHI:
        if split == TRAIN_LABEL:
            return catch22_train_cache_path(level_dir, n_rows)
        return catch22_test_cache_path(level_dir)
    return cache_dir / f"{prefix}{split}_n{n_rows}.npz"


def rows_inside_classes(labels: pd.Series, classes: Sequence[str]) -> tuple[np.ndarray, dict[str, int]]:
    text = labels.astype(str)
    inside = np.flatnonzero(text.isin(list(classes)).to_numpy())
    removed = {name: int((text == name).sum()) for name in FOUR_CLASSES if name not in classes}
    return inside, removed


class LoadContext(NamedTuple):
    cut: str
    seed: int
    n_jobs: int
    feature_space: str


def load_base_split(
    base: TrainingBase,
    split: str,
    ctx: LoadContext,
    n_rows: int | None,
    restrict_ids: set[str] | None = None,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
    rows_removed_by_class: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    rows = select_side_rows(base, split, ctx.cut, n_rows, ctx.seed, restrict_ids)
    path, keep, n_total = rows.path, rows.keep, rows.n_total

    n_selected = n_total if keep is None else len(keep)
    logger.info("%s %s: %d of %d rows (%s)", training_base_id(base), split, n_selected, n_total, path)

    cache_path = catch22_cache_path(base, split, n_selected, rows.subsampled, ctx.seed, ctx.cut, rows.ids_digest)
    catch22, names = get_or_extract_catch22_split(path, cache_path, keep, n_selected, ctx.n_jobs)
    meta_columns = [SAMPLE_ID_COLUMN, DEFECT_GROUP_COL] if ctx.feature_space == FEATURE_SPACE_CATCH22 else None
    meta = read_metadata_frame(path, keep, meta_columns)
    if len(meta) != len(catch22):
        raise ValueError(f"{split}: {len(meta)} metadata rows, {len(catch22)} catch22 rows")

    if tuple(classes) != tuple(FOUR_CLASSES):
        inside, removed = rows_inside_classes(meta[DEFECT_GROUP_COL], classes)
        catch22, meta = catch22[inside], meta.iloc[inside].reset_index(drop=True)
        if rows_removed_by_class is not None:
            rows_removed_by_class.update(removed)
        logger.info(
            "%s %s: %d of %d rows removed %s",
            training_base_id(base),
            split,
            sum(removed.values()),
            n_selected,
            removed,
        )

    features = build_features(catch22, names, meta, ctx.feature_space)
    return features, encode_labels(meta[DEFECT_GROUP_COL]), meta


def build_training_base_classifier(seed: int, fit_mode: str) -> Any:
    from models.tabpfn.models import build_tabpfn_classifier

    clf = build_tabpfn_classifier(random_state=seed, balance_probabilities=True)
    clf.set_params(ignore_pretraining_limits=True, fit_mode=fit_mode)
    return clf


def assert_full_context(clf: Any, n_train: int) -> None:
    if clf.inference_config_.SUBSAMPLE_SAMPLES is not None:
        raise AssertionError(f"SUBSAMPLE_SAMPLES={clf.inference_config_.SUBSAMPLE_SAMPLES}, expected None")
    shapes = [tuple(member.X_train.shape) for member in clf.executor_.ensemble_members]
    logger.info("context after preprocessing: %d ensemble members, shapes %s", len(shapes), shapes)
    context_rows = sorted({shape[0] for shape in shapes})
    if context_rows != [n_train]:
        raise AssertionError(f"context rows {context_rows}, expected {n_train}")


class SidePrediction(NamedTuple):
    confusion: dict[str, Any]
    predictions: pd.DataFrame
    predict_seconds: float


def predict_side(
    clf: Any, X: pd.DataFrame, y: np.ndarray, sample_ids: np.ndarray, classes: Sequence[str] = tuple(FOUR_CLASSES)
) -> SidePrediction:
    predict_start = time.perf_counter()
    proba = to_global_proba(clf.predict_proba(X), clf.classes_)
    predict_seconds = time.perf_counter() - predict_start
    y_pred = proba.argmax(axis=1)
    return SidePrediction(
        confusion_metrics(y, y_pred, classes), predictions_frame(sample_ids, y, y_pred, proba), predict_seconds
    )


def predict_train_side(
    clf: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    train_sample_ids: np.ndarray,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
) -> tuple[dict[str, Any], pd.DataFrame]:
    side = predict_side(clf, X_train, y_train, train_sample_ids, classes)

    train_block: dict[str, Any] = {
        **side.confusion,
        "n_rows": len(X_train),
        "predict_seconds": side.predict_seconds,
    }
    train_block["class_counts"] = train_block.pop("test_class_counts")
    logger.info(
        "train side predicted: n_rows=%d balanced_accuracy=%.4f predict=%.1fs",
        train_block["n_rows"],
        train_block["balanced_accuracy"],
        side.predict_seconds,
    )
    return train_block, side.predictions


class TrainingBaseResult(NamedTuple):
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    predictions_train: pd.DataFrame | None = None


def fit_predict(
    base: TrainingBase,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    test_sample_ids: np.ndarray,
    seed: int,
    fit_mode: str,
    train_sample_ids: np.ndarray | None = None,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
) -> TrainingBaseResult:
    logger.info(
        "%s: n_train=%d n_test=%d n_features=%d", training_base_id(base), len(X_train), len(X_test), X_train.shape[1]
    )
    clf = build_training_base_classifier(seed, fit_mode)

    fit_start = time.perf_counter()
    clf.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_start
    assert_full_context(clf, len(X_train))

    checkpoint_cap = clf.inference_config_.MAX_NUMBER_OF_SAMPLES
    outside_envelope = len(X_train) > checkpoint_cap
    logger.info(
        "%s: checkpoint cap %d rows, outside validated envelope: %s",
        training_base_id(base),
        checkpoint_cap,
        outside_envelope,
    )

    test_side = predict_side(clf, X_test, y_test, test_sample_ids, classes)

    metrics: dict[str, Any] = {
        "training_base": training_base_id(base),
        "level": base.level,
        "material_group": base.material,
        "thickness_bin": base.thickness_bin,
        "seed": seed,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": int(X_train.shape[1]),
        "n_estimators": int(clf.n_estimators),
        "checkpoint_max_samples": int(checkpoint_cap),
        "outside_validated_envelope": bool(outside_envelope),
        "fit_seconds": fit_seconds,
        "predict_seconds": test_side.predict_seconds,
        "train_class_counts": class_counts(y_train),
        **test_side.confusion,
    }
    logger.info(
        "%s done: balanced_accuracy=%.4f f1_macro=%.4f mcc=%.4f fit=%.1fs predict=%.1fs",
        training_base_id(base),
        metrics["balanced_accuracy"],
        metrics["f1_macro"],
        metrics["mcc"],
        fit_seconds,
        test_side.predict_seconds,
    )
    if train_sample_ids is None:
        return TrainingBaseResult(metrics, test_side.predictions)

    train_block, predictions_train = predict_train_side(clf, X_train, y_train, train_sample_ids, classes)
    metrics[TRAIN_BLOCK_KEY] = train_block
    return TrainingBaseResult(metrics, test_side.predictions, predictions_train)


class TrainingBaseFrames(NamedTuple):
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    train_meta: pd.DataFrame
    test_meta: pd.DataFrame
    feature_seconds: float
    rows_removed_by_class: dict[str, dict[str, int]] | None = None


class SharedEncoding(NamedTuple):
    levels: dict[str, list]
    meta_columns: list[str]


def load_test_side(
    base: TrainingBase,
    ctx: LoadContext,
    encoding: SharedEncoding,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
    rows_removed_by_class: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    test_features, y_test, test_meta = load_base_split(
        base,
        TEST_LABEL,
        ctx,
        None,
        classes=classes,
        rows_removed_by_class=rows_removed_by_class,
    )
    assert_shared_feature_space(
        test_features, encoding.meta_columns, f"{training_base_id(base)} test", ctx.feature_space
    )
    X_test = to_tabpfn_numeric(test_features, encoding.levels)
    assert_numeric_frame(X_test, f"{training_base_id(base)} test")
    return X_test, y_test, test_meta


def load_training_base_frames(
    base: TrainingBase,
    ctx: LoadContext,
    n_train_rows: int | None,
    train_restrict_ids: set[str] | None = None,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
) -> TrainingBaseFrames:
    encoding = (
        SharedEncoding({}, [])
        if ctx.feature_space == FEATURE_SPACE_CATCH22
        else SharedEncoding(*shared_encoding(ctx.cut))
    )

    removed_train: dict[str, int] = {}
    removed_test: dict[str, int] = {}

    feature_start = time.perf_counter()
    train_features, y_train, train_meta = load_base_split(
        base,
        TRAIN_LABEL,
        ctx,
        n_train_rows,
        restrict_ids=train_restrict_ids,
        classes=classes,
        rows_removed_by_class=removed_train,
    )
    X_test, y_test, test_meta = load_test_side(
        base,
        ctx,
        encoding,
        classes=classes,
        rows_removed_by_class=removed_test,
    )
    assert_shared_feature_space(
        train_features, encoding.meta_columns, f"{training_base_id(base)} train", ctx.feature_space
    )
    if list(train_features.columns) != list(X_test.columns):
        raise AssertionError(f"{training_base_id(base)}: train and test feature spaces differ")

    X_train = to_tabpfn_numeric(train_features, encoding.levels)
    assert_numeric_frame(X_train, f"{training_base_id(base)} train")
    feature_seconds = time.perf_counter() - feature_start
    removed = {
        name: {TRAIN_LABEL: removed_train[name], TEST_LABEL: removed_test.get(name, 0)} for name in removed_train
    }
    return TrainingBaseFrames(X_train, y_train, X_test, y_test, train_meta, test_meta, feature_seconds, removed)


def run_base(
    base: TrainingBase,
    cut: str,
    seed: int,
    out_dir: Path,
    n_train_rows: int | None,
    n_jobs: int,
    fit_mode: str,
    feature_space: str,
    train_restrict_ids: set[str] | None = None,
    predict_train: bool = False,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
    estimator: str = TABPFN_ESTIMATOR,
) -> tuple[dict[str, Any], pd.DataFrame]:
    if estimator in BASELINE_MODELS:
        assert_baseline_classes(estimator, classes)
        if predict_train:
            raise ValueError(f"{estimator}: --predict-train only for {TABPFN_ESTIMATOR}")
        return baseline_arm.run_baseline_base(base, cut, seed, out_dir, n_train_rows, estimator, train_restrict_ids)
    if estimator != TABPFN_ESTIMATOR:
        raise ValueError(f"unknown estimator {estimator!r}: {TABPFN_ESTIMATOR!r}, {BASELINE_MODELS}")

    frames = load_training_base_frames(
        base, LoadContext(cut, seed, n_jobs, feature_space), n_train_rows, train_restrict_ids, classes
    )
    X_train, y_train, X_test, y_test = frames.X_train, frames.y_train, frames.X_test, frames.y_test

    test_sample_ids = frames.test_meta[SAMPLE_ID_COLUMN].to_numpy()
    train_sample_ids = frames.train_meta[SAMPLE_ID_COLUMN].to_numpy() if predict_train else None
    result = fit_predict(
        base, X_train, y_train, X_test, y_test, test_sample_ids, seed, fit_mode, train_sample_ids, classes
    )
    metrics, predictions = result.metrics, result.predictions

    config = {
        "cut": cut,
        "feature_space": feature_space,
        "fit_mode": fit_mode,
        "n_jobs": n_jobs,
        "n_train_rows_requested": n_train_rows,
        "rows_removed_by_class": frames.rows_removed_by_class or {},
        "balance_probabilities": True,
        "ignore_pretraining_limits": True,
    }
    metrics["cut"] = cut
    metrics["classes"] = list(classes)
    metrics["feature_space"] = feature_space
    metrics["fit_mode"] = fit_mode
    metrics["config"] = config
    metrics["feature_seconds"] = frames.feature_seconds
    metrics["peak_ram_mb"] = peak_ram_mb()
    metrics["peak_vram_mb"] = peak_vram_mb()
    metrics["peak_vram_reserved_mb"] = peak_vram_reserved_mb()

    manifest = build_training_base_manifest(base, cut, feature_space, seed, fit_mode, config, classes)
    write_training_base_artifacts(
        out_dir, predictions, manifest, metrics, context=(X_train, y_train), predictions_train=result.predictions_train
    )
    return metrics, predictions


def default_out_dir(estimator: str = TABPFN_ESTIMATOR, classes: Sequence[str] = tuple(FOUR_CLASSES)) -> Path:
    run_dir = RUN_DIR_PREFIX + run_dir_suffix(estimator, classes) + date.today().strftime("%Y%m%d")
    return paths.results_dir() / RESULTS_SUBDIR / run_dir


def add_shared_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cut", default=GLOBAL_CUT, help=f"Thickness cut (default {GLOBAL_CUT}).")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help=f"Seed (default {RANDOM_STATE}).")
    parser.add_argument("--n-jobs", type=int, default=-1, help="catch22 joblib jobs (default -1).")
