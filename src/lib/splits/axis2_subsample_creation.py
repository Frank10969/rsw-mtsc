from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from lib import paths
from lib.constants import RANDOM_STATE
from lib.logging_setup import configure_root, get_logger
from lib.splits.factory_data import CRITICAL_ERROR_LABEL
from lib.splits.split_bundle import SPLIT_META_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE, proportional_subsample, save_subsample_npz

logger = get_logger(__name__)

TRAIN_SIZES = (10_000, 100_000, 1_000_000)
AXIS2_DATA_SUBDIR = "axis2_scaling"
CLASS_DISTRIBUTION_FILE = "class_distribution.json"
NESTING_NOTE = (
    "For the same seed, each smaller size is a subset of the next larger size (10k subset of 100k subset of 1M)."
)

SUBSAMPLE_SUBDIR = "subsamples"
DRAW_RULE = (
    "Pool = frozen train split minus the external validation indices. The largest set keeps ALL remaining pool "
    "Critical Error samples and fills the other classes proportionally (largest remainder); smaller sets are "
    "nested, stratified subsets of the next larger set with its boosted distribution (10k subset of 100k subset "
    "of 1M)."
)


def axis2_output_dir() -> Path:
    return paths.data_dir() / AXIS2_DATA_SUBDIR


def axis2_subsample_dir(output_dir: Path) -> Path:
    return Path(output_dir) / SUBSAMPLE_SUBDIR


def subsample_npz_path(train_size: int, output_dir: Path | None = None) -> Path:
    root = axis2_output_dir() if output_dir is None else Path(output_dir)
    return size_dir(axis2_subsample_dir(root), train_size) / SUBSAMPLE_FILE


def size_dir(output_dir: Path, train_size: int) -> Path:
    return Path(output_dir) / f"n{train_size}"


def class_counts_fractions(y: np.ndarray, classes_raw: Sequence[str]) -> dict[str, dict[str, float]]:
    n = len(y)
    counts = np.bincount(y, minlength=len(classes_raw))
    return {
        str(classes_raw[i]): {"count": int(counts[i]), "fraction": float(counts[i] / n) if n else 0.0}
        for i in range(len(classes_raw))
    }


def global_counts_fractions(
    priors_global: dict[int, float], n_samples_global: int, classes_raw: Sequence[str]
) -> dict[str, dict[str, float]]:
    return {
        str(classes_raw[i]): {
            "count": round(priors_global.get(i, 0.0) * n_samples_global),
            "fraction": float(priors_global.get(i, 0.0)),
        }
        for i in range(len(classes_raw))
    }


def draw_ce_boosted(pool_local: np.ndarray, y_train: np.ndarray, size: int, ce_code: int, seed: int) -> np.ndarray:
    y_pool = y_train[pool_local]
    ce_local = pool_local[y_pool == ce_code]
    non_ce_local = pool_local[y_pool != ce_code]
    fill = size - len(ce_local)
    if fill < 0:
        raise ValueError(
            f"Largest size {size} < pool Critical Error count {len(ce_local)}; cannot keep all CE. "
            "Increase the largest train size or shrink the validation exclusion."
        )
    filled_local = proportional_subsample(non_ce_local, y_train, fill, seed)
    return np.sort(np.concatenate([ce_local, filled_local]))


def build_distribution_entry(
    train_size: int,
    largest_size: int,
    y_train: np.ndarray,
    subsample_local: np.ndarray,
    classes_raw: Sequence[str],
    priors_global: dict[int, float],
    n_samples_global: int,
    pool_ce_total: int,
    pool_remaining: int,
) -> dict:
    global_dist = global_counts_fractions(priors_global, n_samples_global, classes_raw)
    train_dist = class_counts_fractions(y_train, classes_raw)
    subsample_dist = class_counts_fractions(y_train[subsample_local], classes_raw)
    subsample_ce = subsample_dist[CRITICAL_ERROR_LABEL]["count"]
    if train_size == largest_size:
        rule = (
            f"Largest set: all {pool_ce_total} pool Critical Error samples kept, other classes filled "
            f"proportionally to {train_size} (pool {pool_remaining} rows). CE in set: {subsample_ce}."
        )
    else:
        rule = (
            f"Nested: stratified subset ({train_size}) of the next larger draw with its boosted distribution. "
            f"CE in set: {subsample_ce}."
        )
    return {
        "train_size": train_size,
        "n_subsample": len(subsample_local),
        "global": global_dist,
        "source_train": train_dist,
        "subsample": subsample_dist,
        "critical_error_counts": {
            "global": global_dist[CRITICAL_ERROR_LABEL]["count"],
            "source_train": train_dist[CRITICAL_ERROR_LABEL]["count"],
            "pool_remaining": pool_ce_total,
            "subsample": subsample_ce,
        },
        "sampling_rule": rule,
    }


def create_axis2_subsamples(
    X_train: np.ndarray,
    y_train: np.ndarray,
    point_train: np.ndarray,
    split_meta: dict,
    val_local_indices: np.ndarray,
    output_dir: Path,
    train_sizes: Sequence[int] = TRAIN_SIZES,
    seed: int = RANDOM_STATE,
) -> dict:
    output_dir = Path(output_dir)
    subsample_dir = axis2_subsample_dir(output_dir)
    classes_raw = [str(c) for c in split_meta["classes_raw"]]
    ce_code = classes_raw.index(CRITICAL_ERROR_LABEL)
    priors_global = {int(k): v for k, v in split_meta["priors_global"].items()}
    n_samples_global = split_meta["n_samples"]

    pool_mask = np.ones(len(y_train), dtype=bool)
    pool_mask[np.asarray(val_local_indices, dtype=int)] = False
    pool_local = np.nonzero(pool_mask)[0]
    pool_ce_total = int((y_train[pool_local] == ce_code).sum())

    sizes_desc = sorted(train_sizes, reverse=True)
    largest = sizes_desc[0]
    draws = {largest: draw_ce_boosted(pool_local, y_train, largest, ce_code, seed)}
    for larger, smaller in itertools.pairwise(sizes_desc):
        draws[smaller] = proportional_subsample(draws[larger], y_train, smaller, seed)

    sizes_payload = {}
    for train_size in sorted(train_sizes):
        subsample_local = draws[train_size]
        npz_path = size_dir(subsample_dir, train_size) / SUBSAMPLE_FILE
        if npz_path.exists():
            logger.info("Subsample n=%d exists at %s; not overwriting", train_size, npz_path)
        else:
            save_subsample_npz(
                X_train[subsample_local],
                y_train[subsample_local],
                point_train[subsample_local],
                subsample_local,
                npz_path,
            )
        sizes_payload[str(train_size)] = build_distribution_entry(
            train_size,
            largest,
            y_train,
            subsample_local,
            classes_raw,
            priors_global,
            n_samples_global,
            pool_ce_total,
            len(pool_local),
        )

    distribution = {
        "dataset": split_meta.get("dataset_name", ""),
        "seed": int(seed),
        "nesting_note": NESTING_NOTE,
        "draw_rule": DRAW_RULE,
        "n_pool_remaining": len(pool_local),
        "pool_critical_error_total": pool_ce_total,
        "sizes": sizes_payload,
    }
    subsample_dir.mkdir(parents=True, exist_ok=True)
    (subsample_dir / CLASS_DISTRIBUTION_FILE).write_text(json.dumps(distribution, indent=2), encoding="utf-8")
    logger.info("Wrote class distribution for sizes %s to %s", sorted(train_sizes), subsample_dir)
    return distribution


def load_axis2_subsample(
    train_size: int, output_dir: Path | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = subsample_npz_path(train_size, output_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Axis 2 subsample n={train_size} not found at {path}. Create it first: "
            "python -m lib.splits.axis2_subsample_creation"
        )
    with np.load(path) as d:
        return d["X"], d["y"], d["point"].astype(str), d["local_indices"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Axis 2 nested training subsamples (10k/100k/1M).")
    parser.add_argument(
        "--train-sizes",
        type=int,
        nargs="+",
        default=list(TRAIN_SIZES),
        help="Override sizes, e.g. for a small run: --train-sizes 1000 (default 10000 100000 1000000).",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Seed (default lib.constants.RANDOM_STATE).")
    parser.add_argument("--split-dir", default=None, help="Frozen split bundle dir (default <DATA_DIR>/frozen_split).")
    parser.add_argument("--output-dir", default=None, help="Output dir (default <DATA_DIR>/axis2_scaling).")
    args = parser.parse_args(argv)
    configure_root()

    split_dir = Path(args.split_dir) if args.split_dir is not None else frozen_split_dir()
    output_dir = Path(args.output_dir) if args.output_dir is not None else axis2_output_dir()
    split_meta = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))

    from lib.splits.axis2_val_creation import load_frozen_train, load_val_indices

    X_train, y_train, point_train = load_frozen_train(split_dir)
    val_local = load_val_indices(output_dir)
    create_axis2_subsamples(
        X_train, y_train, point_train, split_meta, val_local, output_dir, args.train_sizes, args.seed
    )
    logger.info("Axis 2 subsamples written to %s", axis2_subsample_dir(output_dir))


if __name__ == "__main__":
    main()
