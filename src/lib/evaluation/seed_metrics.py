from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef

from lib.evaluation.metrics import calculate_metrics

SEED_AGG_KEYS = (
    "train_f1_macro",
    "test_f1_macro",
    "generalization_gap_f1_macro",
    "train_accuracy",
    "test_accuracy",
    "generalization_gap_accuracy",
    "test_f1_weighted",
    "test_mcc",
    "roc_auc_macro",
    "roc_auc_weighted",
    "roc_auc_ovo",
)


def pipeline_metrics(
    pipeline_id: str,
    y_train: NDArray[Any],
    y_pred_train: NDArray[Any],
    y_test: NDArray[Any],
    y_pred_test: NDArray[Any],
    y_proba_test: NDArray[Any],
    classes_raw: NDArray[Any],
) -> dict[str, Any]:
    n_classes = len(classes_raw)
    train_f1 = float(f1_score(y_train, y_pred_train, average="macro", zero_division=0))
    test_f1 = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))
    train_acc = float(accuracy_score(y_train, y_pred_train))
    test_acc = float(accuracy_score(y_test, y_pred_test))
    roc = calculate_metrics(y_test, y_pred_test, y_proba_test)
    return {
        "pipeline": pipeline_id,
        "train_f1_macro": train_f1,
        "test_f1_macro": test_f1,
        "generalization_gap_f1_macro": train_f1 - test_f1,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "generalization_gap_accuracy": train_acc - test_acc,
        "test_f1_weighted": float(roc["f1_weighted"]),
        "test_mcc": float(matthews_corrcoef(y_test, y_pred_test)),
        "roc_auc_macro": float(roc["roc_auc_macro"]),
        "roc_auc_weighted": float(roc["roc_auc_weighted"]),
        "roc_auc_ovo": float(roc["roc_auc_ovo"]),
        "confusion_matrix": confusion_matrix(y_test, y_pred_test, labels=np.arange(n_classes)).tolist(),
        "class_names": [str(raw_class) for raw_class in classes_raw],
    }


def aggregate_seed_metrics(per_seed: list[dict[str, Any]], seeds: tuple[int, ...]) -> dict[str, Any]:
    record = dict(per_seed[0])
    for key in SEED_AGG_KEYS:
        values = np.array([m[key] for m in per_seed], dtype=float)
        record[key] = float(values.mean())
        record[f"{key}_mean"] = float(values.mean())
        record[f"{key}_std"] = float(values.std(ddof=0))
    record["seeds"] = list(seeds)
    record["per_seed"] = [{key: float(m[key]) for key in SEED_AGG_KEYS} for m in per_seed]
    return record
