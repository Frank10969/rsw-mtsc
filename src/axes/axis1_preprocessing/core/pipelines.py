from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from lib.constants import RANDOM_STATE
from lib.preprocessing import MainTrimmer, P1PadAligner, P2MainGlobalZ, P3MainLocalZ, P4MainPointZ

MINIROCKET_N_KERNELS = 10000
MINIROCKET_N_JOBS = -1
N_SEED_REPEATS = 5
MINIROCKET_SEEDS = tuple(RANDOM_STATE + i for i in range(N_SEED_REPEATS))
NO_TRIM = 0

DEFAULT_MODEL = "minirocket"

POINT_PIPELINE = "main_point_z"
PIPELINE_IDS = [
    "pad_align",
    "pad_global_z",
    "pad_instance_z",
    "pad_point_z",
    "main_trim",
    "main_global_z",
    "main_instance_z",
    POINT_PIPELINE,
]

TRIM_LEVELS = ("pad", "main")
NORM_LEVELS = ("none", "global_z", "instance_z", "point_z")
PIPELINE_LEVELS = {
    "pad_align": ("pad", "none"),
    "pad_global_z": ("pad", "global_z"),
    "pad_instance_z": ("pad", "instance_z"),
    "pad_point_z": ("pad", "point_z"),
    "main_trim": ("main", "none"),
    "main_global_z": ("main", "global_z"),
    "main_instance_z": ("main", "instance_z"),
    "main_point_z": ("main", "point_z"),
}


PIPELINE_TRANSFORMERS: dict[str, Callable[[], Any]] = {
    "pad_align": P1PadAligner,
    "pad_global_z": lambda: P2MainGlobalZ(n_trim_start=NO_TRIM, n_trim_end=NO_TRIM),
    "pad_instance_z": lambda: P3MainLocalZ(n_trim_start=NO_TRIM, n_trim_end=NO_TRIM),
    "pad_point_z": lambda: P4MainPointZ(n_trim_start=NO_TRIM, n_trim_end=NO_TRIM),
    "main_trim": MainTrimmer,
    "main_global_z": P2MainGlobalZ,
    "main_instance_z": P3MainLocalZ,
    "main_point_z": P4MainPointZ,
}
POINT_PIPELINES = ("pad_point_z", POINT_PIPELINE)


def transform_train_test(
    pipeline_id: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    point_train: np.ndarray,
    point_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    factory = PIPELINE_TRANSFORMERS.get(pipeline_id)
    if factory is None:
        raise ValueError(f"Unknown pipeline {pipeline_id!r}")
    transformer = factory()
    if pipeline_id in POINT_PIPELINES:
        transformer.fit(X_train, point_train)
        return (
            transformer.transform(X_train, point_train),
            transformer.transform(X_test, point_test),
            {
                "orphan_fallback_count": transformer.orphan_fallback_count_,
                "orphan_fallback_fraction": transformer.orphan_fallback_fraction_,
            },
        )
    transformer.fit(X_train)
    return transformer.transform(X_train), transformer.transform(X_test), {}


def make_estimator(model: str, seed: int, use_gpu: bool = True, pasting_batch_rows: int | None = None) -> Any:
    if model == "minirocket":
        from models.minirocket.estimator import MiniRocketEstimator

        return MiniRocketEstimator(
            n_kernels=MINIROCKET_N_KERNELS,
            random_state=seed,
            n_jobs=MINIROCKET_N_JOBS,
        )
    if model == "quant":
        from models.quant.estimator import QuantEstimator

        return QuantEstimator(
            random_state=seed,
            n_jobs=MINIROCKET_N_JOBS,
            use_gpu=use_gpu,
            class_weight="balanced",
            pasting_batch_rows=pasting_batch_rows,
        )
    raise ValueError(f"Unknown model {model!r}")


def collect_pipeline_stats(
    results: list[dict[str, Any]], metric: str
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    mean_by_pipeline: dict[tuple[str, str], float] = {}
    std_by_pipeline: dict[tuple[str, str], float] = {}
    for record in results:
        pipeline = PIPELINE_LEVELS.get(record["pipeline"])
        if pipeline is None:
            continue
        mean_by_pipeline[pipeline] = float(record[metric])
        std_by_pipeline[pipeline] = float(record.get(f"{metric}_std", 0.0))
    return mean_by_pipeline, std_by_pipeline


def rms_noise(std_by_pipeline: dict[tuple[str, str], float], pipelines: list[tuple[str, str]]) -> float:
    variances = [std_by_pipeline.get(pipeline, 0.0) ** 2 for pipeline in pipelines]
    return float(np.sqrt(np.mean(variances))) if variances else 0.0


EFFECT_NORMS = [norm for norm in NORM_LEVELS if norm != "none"]


def trim_main_effect(
    mean_by_pipeline: dict[tuple[str, str], float], std_by_pipeline: dict[tuple[str, str], float]
) -> dict[str, float]:
    trim_pairs = [(("main", norm), ("pad", norm)) for norm in NORM_LEVELS]
    effect = float(np.mean([mean_by_pipeline[a] - mean_by_pipeline[b] for a, b in trim_pairs]))
    return {
        "effect": effect,
        "noise": rms_noise(std_by_pipeline, [pipeline for pair in trim_pairs for pipeline in pair]),
    }


def norm_main_effects(
    mean_by_pipeline: dict[tuple[str, str], float], std_by_pipeline: dict[tuple[str, str], float]
) -> dict[str, dict[str, float]]:
    effects: dict[str, dict[str, float]] = {}
    for norm in EFFECT_NORMS:
        pairs = [((trim, norm), (trim, "none")) for trim in TRIM_LEVELS]
        effect = float(np.mean([mean_by_pipeline[a] - mean_by_pipeline[b] for a, b in pairs]))
        effects[norm] = {
            "effect": effect,
            "noise": rms_noise(std_by_pipeline, [pipeline for pair in pairs for pipeline in pair]),
        }
    return effects


def trim_x_norm_interactions(
    mean_by_pipeline: dict[tuple[str, str], float], std_by_pipeline: dict[tuple[str, str], float]
) -> dict[str, dict[str, float]]:
    interactions: dict[str, dict[str, float]] = {}
    for norm in EFFECT_NORMS:
        effect = (mean_by_pipeline[("main", norm)] - mean_by_pipeline[("main", "none")]) - (
            mean_by_pipeline[("pad", norm)] - mean_by_pipeline[("pad", "none")]
        )
        interactions[norm] = {
            "effect": float(effect),
            "noise": rms_noise(std_by_pipeline, [("main", norm), ("main", "none"), ("pad", norm), ("pad", "none")]),
        }
    return interactions


def compute_factorial_effects(results: list[dict[str, Any]], metric: str = "test_f1_macro") -> dict[str, Any]:
    mean_by_pipeline, std_by_pipeline = collect_pipeline_stats(results, metric)
    return {
        "metric": metric,
        "pipelines": {f"{t}|{n}": mean_by_pipeline.get((t, n)) for t in TRIM_LEVELS for n in NORM_LEVELS},
        "pipeline_std": {f"{t}|{n}": std_by_pipeline.get((t, n)) for t in TRIM_LEVELS for n in NORM_LEVELS},
        "trim_main_effect": trim_main_effect(mean_by_pipeline, std_by_pipeline),
        "norm_main_effects": norm_main_effects(mean_by_pipeline, std_by_pipeline),
        "trim_x_norm_interactions": trim_x_norm_interactions(mean_by_pipeline, std_by_pipeline),
    }
