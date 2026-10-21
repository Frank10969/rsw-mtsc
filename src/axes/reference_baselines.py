from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from axes.axis2_architecture_scaling.baseline_cell import PointLookupBaseline
from lib import paths
from lib.evaluation.metrics import aggregate_metrics_from_confusion_matrix, metrics_from_confusion_matrix
from lib.logging_setup import get_logger
from lib.splits.split_bundle import (
    POOLED_DATASET,
    SPLIT_META_FILE,
    SPLIT_TEST_META_FILE,
    SPLIT_TRAIN_META_FILE,
    frozen_split_dir,
)

logger = get_logger(__name__)

GROUP_COL = "defect_group"
POINT_COL = "point"
MAJORITY_LABEL = "OK"


def output_dir() -> Path:
    return paths.results_dir() / "axes" / "baselines" / POOLED_DATASET


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    split_dir = frozen_split_dir()
    columns = [GROUP_COL, POINT_COL]
    train = pd.read_parquet(split_dir / SPLIT_TRAIN_META_FILE, columns=columns)
    test = pd.read_parquet(split_dir / SPLIT_TEST_META_FILE, columns=columns)
    meta = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))
    return train, test, meta


def point_majority_lookup(train: pd.DataFrame, classes: list[str]) -> tuple[pd.Series, list[str]]:
    baseline = PointLookupBaseline().fit(
        None, train[GROUP_COL].map(classes.index).to_numpy(), points=train[POINT_COL].to_numpy()
    )
    names = [classes[index] for index in baseline.classes_]
    lookup = pd.Series(
        {point: names[counts.argmax()] for point, counts in baseline.point_counts_.items()}, name=GROUP_COL, dtype=str
    )
    lookup.index.name = POINT_COL
    tied_points = sorted(
        point for point, counts in baseline.point_counts_.items() if (counts == counts.max()).sum() > 1
    )
    return lookup, tied_points


def metric_record(name: str, matrix: np.ndarray, classes: list[str]) -> dict:
    f1, precision, recall = metrics_from_confusion_matrix(matrix)
    return {
        "reference": name,
        "n_test": int(matrix.sum()),
        "class_names": classes,
        "metrics": aggregate_metrics_from_confusion_matrix(matrix),
        "per_defect_group": {
            label: {
                "support": int(matrix[i].sum()),
                "recall": float(recall[i]),
                "precision": float(precision[i]),
                "f1": float(f1[i]),
            }
            for i, label in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Majority-class and point-majority reference baselines (frozen test split)."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Output dir (default <RESULTS_DIR>/axes/baselines/pooled)."
    )
    args = parser.parse_args()
    out_dir = args.output_dir if args.output_dir is not None else output_dir()

    train, test, meta = load_split()
    classes = sorted(meta["classes_raw"])
    y_true = test[GROUP_COL].astype(str)

    majority = metric_record(
        "majority_class",
        confusion_matrix(y_true, pd.Series(MAJORITY_LABEL, index=test.index), labels=classes),
        classes,
    )

    train_majority = str(train[GROUP_COL].value_counts().idxmax())
    lookup, tied_points = point_majority_lookup(train, classes)
    predicted = test[POINT_COL].map(lookup)
    orphan_points = sorted(test.loc[predicted.isna(), POINT_COL].unique())
    predicted = predicted.fillna(train_majority).astype(str)

    point_majority = metric_record(
        "point_majority",
        confusion_matrix(y_true, predicted, labels=classes),
        classes,
    )
    point_majority["points"] = {
        "train_points": len(lookup),
        "test_points": int(test[POINT_COL].nunique()),
        "points_with_tie": len(tied_points),
        "points_without_train_support": len(orphan_points),
        "test_cases_without_train_support": int((~test[POINT_COL].isin(lookup.index)).sum()),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in [
        ("majority_class.json", majority),
        ("point_majority.json", point_majority),
    ]:
        payload = {"dataset": POOLED_DATASET, **payload}
        (out_dir / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = pd.DataFrame([{"reference": ref["reference"], **ref["metrics"]} for ref in (majority, point_majority)])
    summary.to_csv(out_dir / "baselines_summary.csv", index=False)
    logger.info("Reference values:\n%s", summary.to_string(index=False))
    logger.info("Points: %s", json.dumps(point_majority["points"], ensure_ascii=False))
    logger.info("Output: %s", out_dir)


if __name__ == "__main__":
    main()
