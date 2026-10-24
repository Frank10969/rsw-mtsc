"""Point-majority reference fitted on the train subsample of a run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from lib.evaluation.metrics import metric_record
from lib.io import write_text_atomic
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE
from models.point_majority.estimator import GROUP_COL, POINT_COL, point_majority_lookup

OUTPUT_FILE = "point_majority_subsample.json"


def load_labels(path: Path, classes: list[str]) -> pd.DataFrame:
    """Return point id and class name of every weld in a split archive."""
    with np.load(path) as archive:
        return pd.DataFrame({POINT_COL: archive["point"].astype(str), GROUP_COL: np.asarray(classes)[archive["y"]]})


def point_reference(run_dir: Path) -> dict:
    """Score the point-majority lookup on the frozen test split.

    Parameters
    ----------
    run_dir : Path
        Run directory holding the train subsample.

    Returns
    -------
    record : dict
        Metric record with confusion matrix, ``"n_train"`` and point coverage counts under ``"points"``.
    """
    split_dir = frozen_split_dir()
    classes_raw = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))["classes_raw"]
    classes = sorted(classes_raw)
    train = load_labels(run_dir / SUBSAMPLE_FILE, classes_raw)
    test = load_labels(split_dir / SPLIT_TEST_FILE, classes_raw)

    fallback = str(train[GROUP_COL].value_counts().idxmax())
    lookup, tied_points = point_majority_lookup(train, classes)
    predicted = test[POINT_COL].map(lookup)
    # Test points without train welds get the train majority class.
    orphan_points = test.loc[predicted.isna(), POINT_COL].unique()
    predicted = predicted.fillna(fallback).astype(str)

    record = metric_record(
        "point_majority_subsample",
        confusion_matrix(test[GROUP_COL], predicted, labels=classes),
        classes,
    )
    record["n_train"] = len(train)
    record["points"] = {
        "train_points": len(lookup),
        "test_points": int(test[POINT_COL].nunique()),
        "points_with_tie": len(tied_points),
        "points_without_train_support": len(orphan_points),
        "test_cases_without_train_support": int((~test[POINT_COL].isin(lookup.index)).sum()),
    }
    return record


def write_point_reference(run_dir: Path) -> dict:
    """Write the point-majority reference to the run directory and return it."""
    record = point_reference(run_dir)
    write_text_atomic(run_dir / OUTPUT_FILE, json.dumps(record, indent=2, ensure_ascii=False))
    return record
