from __future__ import annotations

import numpy as np
import pandas as pd

from axes.axis3_heterogeneity.core import context_scaling as cs

OK = "OK"
SURFACE = "Surface Defect"
BURNT = "Burnt Spot"
CRITICAL = "Critical Error"


def imbalanced_labels(counts: dict[str, int]) -> np.ndarray:
    return np.array([label for label, count in counts.items() for _ in range(count)], dtype=object)


def test_class_allocation_applies_floor_without_overdrawing_and_sums_exactly() -> None:
    counts = {OK: 9_800, SURFACE: 140, BURNT: 56, CRITICAL: 4}

    proportional = cs.class_allocation(counts, 2_500, minimum_per_class=0)
    lifted_five = cs.class_allocation(counts, 2_500, minimum_per_class=5)
    lifted_ten = cs.class_allocation(counts, 2_500, minimum_per_class=10)

    assert proportional[CRITICAL] == 1
    assert lifted_five[CRITICAL] == 4
    assert lifted_ten[CRITICAL] == 4
    assert sum(lifted_five.values()) == 2_500
    assert sum(lifted_ten.values()) == 2_500

    larger_rare = {OK: 9_800, SURFACE: 140, BURNT: 40, CRITICAL: 20}
    take_five = cs.class_allocation(larger_rare, 2_500, minimum_per_class=5)
    take_ten = cs.class_allocation(larger_rare, 2_500, minimum_per_class=10)
    assert take_five[CRITICAL] == 5
    assert take_ten[CRITICAL] == 10
    assert sum(take_five.values()) == 2_500
    assert sum(take_ten.values()) == 2_500
    assert cs.lifted_classes(larger_rare, 2_500, minimum_per_class=10) == [CRITICAL]


def test_stratified_positions_respects_floor_and_seed_determinism() -> None:
    labels = imbalanced_labels({OK: 940, SURFACE: 40, BURNT: 10, CRITICAL: 10})

    pos_a = cs.stratified_positions(labels, 200, seed=40, minimum_per_class=5)
    pos_a_repeat = cs.stratified_positions(labels, 200, seed=40, minimum_per_class=5)
    pos_b = cs.stratified_positions(labels, 200, seed=42, minimum_per_class=5)

    np.testing.assert_array_equal(pos_a, pos_a_repeat)
    assert not np.array_equal(pos_a, pos_b)
    assert len(pos_a) == 200
    drawn_counts = pd.Series(labels[pos_a]).value_counts().to_dict()
    assert drawn_counts[CRITICAL] == 5
    assert drawn_counts[BURNT] == 5
