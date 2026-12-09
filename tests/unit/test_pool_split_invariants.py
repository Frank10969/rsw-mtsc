from __future__ import annotations

import logging

import pandas as pd
import pytest

from lib.splits.axis3.layout import (
    DEFECT_GROUP_COL,
    POINT_COLUMN,
    SAMPLE_ID_COL,
    SPLIT_COL,
    TEST_LABEL,
    TRAIN_LABEL,
)
from lib.splits.axis3.pool_splits import (
    INVARIANT3_MIN_CLASS_SAMPLES,
    check_class_balance,
    check_train_test_disjoint,
    log_invariant_results,
)

LOGGER_NAME = "lib.splits.axis3.pool_splits"


def labeled_pool(n_train: int, n_test: int, test_labels: list[str]) -> pd.DataFrame:
    n_rows = n_train + n_test
    labels = ["OK"] * n_train + test_labels
    assert len(labels) == n_rows
    return pd.DataFrame(
        {
            SAMPLE_ID_COL: [f"s{index}" for index in range(n_rows)],
            DEFECT_GROUP_COL: labels,
            POINT_COLUMN: [f"p{index}" for index in range(n_rows)],
            SPLIT_COL: [TRAIN_LABEL] * n_train + [TEST_LABEL] * n_test,
        }
    )


def test_class_balance_only_notes_classes_below_the_floor() -> None:
    labeled = labeled_pool(8, 2, ["OK", "Burnt Spot"])

    result = check_class_balance(labeled, "conv_steel_t1")

    assert result.ok
    assert result.violations == []
    assert result.name == "class_balance[conv_steel_t1]"
    assert len(result.notes) == 2
    assert all(f"below the assertion floor {INVARIANT3_MIN_CLASS_SAMPLES}" in note for note in result.notes)


def test_class_balance_flags_a_class_whose_test_share_deviates() -> None:
    labeled = labeled_pool(2 * INVARIANT3_MIN_CLASS_SAMPLES, 4, ["Burnt Spot"] * 4)

    result = check_class_balance(labeled, "phs_t2")

    assert not result.ok
    assert result.violations == [
        f"phs_t2 OK: test share {0.0:.4f} deviates 100.0% from train share {1.0:.4f} (tolerance 20%)"
    ]


def test_log_invariant_results_returns_false_and_logs_each_violation(caplog: pytest.LogCaptureFixture) -> None:
    clean = labeled_pool(8, 2, ["OK", "OK"])
    clash = clean.assign(**{SPLIT_COL: [TRAIN_LABEL] * 5 + [TEST_LABEL] * 5})
    clash.loc[5, SAMPLE_ID_COL] = clash.loc[0, SAMPLE_ID_COL]
    results = [
        check_train_test_disjoint({"manifest_a": clean}),
        check_train_test_disjoint({"manifest_b": clash}),
        check_class_balance(clean, "pool_x"),
    ]

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        ok = log_invariant_results(results, "global")

    assert ok is False
    assert [record.getMessage() for record in caplog.records] == [
        "Invariant ok (global cut): train_test_disjoint",
        "Invariant violated (global cut) train_test_disjoint: manifest_b: 1 sample_ids are in train and test",
        "Invariant note (global cut) class_balance[pool_x]: pool_x OK: 10 samples below the assertion floor 50"
        f" (train share {1.0:.4f}, test share {1.0:.4f})",
        "Invariant ok (global cut): class_balance[pool_x]",
    ]
    assert [record.levelno for record in caplog.records] == [logging.INFO, logging.ERROR, logging.INFO, logging.INFO]


def test_log_invariant_results_returns_true_when_all_checks_pass() -> None:
    clean = labeled_pool(8, 2, ["OK", "OK"])

    assert log_invariant_results([check_train_test_disjoint({"manifest_a": clean})], "local") is True
