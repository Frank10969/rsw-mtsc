from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.group_shapley import (
    COALITIONS_STEM,
    CONTRIBUTIONS_STEM,
    EMPTY_COALITION_VALUE,
    GROUPS,
    all_coalitions,
    column_group,
    contribution_table,
    evaluate_coalitions,
    group_permutations,
    hybrid_coalition_votes,
    shapley_values,
    tabpfn_game,
)
from lib.columns import CHANNEL_COLUMNS
from lib.feature_extraction import get_catch22_feature_names
from lib.paths import DEFAULT_RESULTS_DIR

TABLES_DIR = DEFAULT_RESULTS_DIR / "axis2" / "tables"

# published contributions per group and v(all), seed 42
PUBLISHED_CONTRIBUTIONS = [
    ("tabpfn_icl", 10_000, 0.195, 0.154, 0.038, 0.018, 0.654),
    ("tabpfn_icl", 100_000, 0.141, 0.143, 0.090, 0.109, 0.734),
    ("tabpfn_icl", 1_000_000, 0.175, 0.116, 0.099, 0.144, 0.785),
    ("hybrid", 10_000, 0.004, 0.002, 0.026, 0.050, 0.333),
    ("hybrid", 100_000, 0.036, 0.069, 0.050, 0.155, 0.560),
    ("hybrid", 1_000_000, 0.046, 0.157, 0.028, 0.230, 0.710),
]


def test_additive_game_returns_each_group_its_own_gain() -> None:
    gains = {"process": 0.2, "sheet": 0.1, "point": 0.05, "time_series": 0.15}
    values = {
        coalition: EMPTY_COALITION_VALUE + sum(gains[group] for group in coalition) for coalition in all_coalitions()
    }

    assert shapley_values(values) == pytest.approx(gains)


def test_pair_interaction_is_split_equally_and_contributions_sum_to_full_gain() -> None:
    values = {
        coalition: EMPTY_COALITION_VALUE + (0.3 if {"sheet", "time_series"} <= coalition else 0.0)
        for coalition in all_coalitions()
    }

    contributions = shapley_values(values)

    assert contributions == pytest.approx({"process": 0.0, "sheet": 0.15, "point": 0.0, "time_series": 0.15})
    assert sum(contributions.values()) == pytest.approx(values[frozenset(GROUPS)] - EMPTY_COALITION_VALUE)


def test_single_group_marginal_weights_follow_coalition_size() -> None:
    # process adds 1 only when joining exactly the coalition {sheet}
    values = dict.fromkeys(all_coalitions(), 0.0)
    values[frozenset({"process", "sheet"})] = 1.0

    assert shapley_values(values)["process"] == pytest.approx(1 / 12)


def test_all_coalitions_lists_sixteen_distinct_sets() -> None:
    coalitions = all_coalitions()

    assert len(set(coalitions)) == 16
    assert coalitions[0] == frozenset()
    assert coalitions[-1] == frozenset(GROUPS)


@pytest.mark.parametrize(
    ("model", "train_size", "process", "sheet", "point", "time_series", "full"), PUBLISHED_CONTRIBUTIONS
)
def test_shipped_coalitions_reproduce_published_contributions(
    model: str, train_size: int, process: float, sheet: float, point: float, time_series: float, full: float
) -> None:
    coalitions = pd.read_csv(TABLES_DIR / f"{COALITIONS_STEM}.csv")

    row = contribution_table(coalitions).set_index(["model", "train_size"]).loc[(model, train_size)]

    expected = {"process": process, "sheet": sheet, "point": point, "time_series": time_series}
    assert row[list(GROUPS)].to_dict() == pytest.approx(expected, abs=5e-4)
    assert row["balanced_accuracy_all"] == pytest.approx(full, abs=5e-4)


def test_shipped_contributions_match_shipped_coalitions() -> None:
    coalitions = pd.read_csv(TABLES_DIR / f"{COALITIONS_STEM}.csv")
    shipped = pd.read_csv(TABLES_DIR / f"{CONTRIBUTIONS_STEM}.csv")

    pd.testing.assert_frame_equal(contribution_table(coalitions), shipped)


@pytest.mark.parametrize(
    ("column", "group"),
    [
        ("point", "point"),
        ("total_thickness", "sheet"),
        ("material_type_Mild Steel", "sheet"),
        ("sheet_thickness", "process"),
        ("sheet_thickness_after_force", "process"),
        ("preimpulse", "process"),
    ],
)
def test_metadata_columns_fall_into_their_group(column: str, group: str) -> None:
    assert column_group(column, get_catch22_feature_names(CHANNEL_COLUMNS)) == group


def test_only_listed_catch22_columns_form_the_time_series_group() -> None:
    catch22_columns = get_catch22_feature_names(CHANNEL_COLUMNS)

    assert len(catch22_columns) == 66
    assert {column_group(column, catch22_columns) for column in catch22_columns} == {"time_series"}
    assert column_group("force_extra", catch22_columns) == "process"


N_CASES = 20
PROCESS_COLUMNS = ["preimpulse", "current_level"]
SHEET_COLUMNS = ["total_thickness", "material_type_Mild Steel"]


def encoded_metadata() -> pd.DataFrame:
    # each value encodes its row, so a moved row can be traced back
    rows = np.arange(N_CASES)
    columns = [*PROCESS_COLUMNS, *SHEET_COLUMNS, "point"]
    return pd.DataFrame({column: rows * 10 + offset for offset, column in enumerate(columns)})


def source_rows(frame: pd.DataFrame, column: str, offset: int) -> np.ndarray:
    return ((frame[column].to_numpy() - offset) // 10).astype(int)


class RecordingMetadataModel:
    def __init__(self) -> None:
        self.frames: list[pd.DataFrame] = []

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        self.frames.append(frame.copy())
        return np.zeros(len(frame), dtype=int)


def coalition_votes(coalition: frozenset[str], model: RecordingMetadataModel) -> np.ndarray:
    hydra = np.arange(N_CASES)
    quant = np.arange(N_CASES) + 100
    permutations = group_permutations(N_CASES, seed=42)
    return hybrid_coalition_votes(coalition, hydra, quant, model.predict, encoded_metadata(), permutations)


def test_omitted_metadata_groups_move_as_blocks_and_included_groups_stay() -> None:
    model = RecordingMetadataModel()

    coalition_votes(frozenset({"sheet", "time_series"}), model)

    (frame,) = model.frames
    identity = np.arange(N_CASES)
    process_rows = source_rows(frame, "preimpulse", 0)
    assert not np.array_equal(process_rows, identity)
    np.testing.assert_array_equal(source_rows(frame, "current_level", 1), process_rows)
    assert not np.array_equal(source_rows(frame, "point", 4), identity)
    pd.testing.assert_frame_equal(frame[SHEET_COLUMNS], encoded_metadata()[SHEET_COLUMNS])


def test_omitted_time_series_reorders_hydra_and_quant_votes_together() -> None:
    model = RecordingMetadataModel()

    votes = coalition_votes(frozenset({"process", "sheet", "point"}), model)

    hydra_rows, quant_rows = votes[0], votes[1] - 100
    assert not np.array_equal(hydra_rows, np.arange(N_CASES))
    np.testing.assert_array_equal(hydra_rows, quant_rows)
    pd.testing.assert_frame_equal(model.frames[0], encoded_metadata())


def test_full_coalition_leaves_all_inputs_unchanged() -> None:
    model = RecordingMetadataModel()

    votes = coalition_votes(frozenset(GROUPS), model)

    np.testing.assert_array_equal(votes[0], np.arange(N_CASES))
    np.testing.assert_array_equal(votes[1], np.arange(N_CASES) + 100)
    pd.testing.assert_frame_equal(model.frames[0], encoded_metadata())


def test_each_group_keeps_one_permutation_across_coalitions() -> None:
    model = RecordingMetadataModel()

    coalition_votes(frozenset({"sheet"}), model)
    coalition_votes(frozenset({"point"}), model)

    first, second = model.frames
    np.testing.assert_array_equal(source_rows(first, "preimpulse", 0), source_rows(second, "preimpulse", 0))


def test_empty_coalition_gets_fixed_value_without_evaluation() -> None:
    evaluated: list[frozenset[str]] = []

    def game(coalition: frozenset[str]) -> float:
        evaluated.append(coalition)
        return 0.5

    values = evaluate_coalitions(game)

    assert values[frozenset()] == EMPTY_COALITION_VALUE
    assert len(evaluated) == 15
    assert frozenset() not in evaluated


class RecordingEstimator:
    def __init__(self) -> None:
        self.fit_columns: list[str] = []

    def fit(self, X: pd.DataFrame, y: Any) -> RecordingEstimator:
        self.fit_columns = list(X.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X), dtype=int)


def test_tabpfn_game_refits_on_the_columns_of_the_coalition() -> None:
    catch22_columns = get_catch22_feature_names(CHANNEL_COLUMNS)
    columns = [*catch22_columns, *PROCESS_COLUMNS, *SHEET_COLUMNS, "point"]
    X = pd.DataFrame(np.zeros((4, len(columns))), columns=columns)
    y = np.array([0, 1, 2, 3])
    estimator = RecordingEstimator()

    game = tabpfn_game(X, y, X, y, catch22_columns, lambda: estimator)
    value = game(frozenset({"point", "time_series"}))

    assert estimator.fit_columns == [*catch22_columns, "point"]
    assert value == pytest.approx(0.25)
