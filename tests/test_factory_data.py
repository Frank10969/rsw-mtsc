from __future__ import annotations

import pandas as pd
import pytest

from lib.splits.axis3.pool_build import clean_batch
from lib.splits.factory_data import (
    FACTORY_A_EXCLUDE_GROUPS,
    FACTORY_A_GROUP_MAP,
    FACTORY_B_EXCLUDE_GROUPS,
    FACTORY_B_GROUP_MAP,
    SplitCreationError,
    apply_factory_filters,
)
from lib.splits.sample_identity import (
    AHSS_COL,
    IF_COL,
    MILD_COL,
    PHS_COL,
    assign_material_group,
    consolidate_conv_material,
)

FACTORY_RULES = {
    "B": (FACTORY_B_GROUP_MAP, FACTORY_B_EXCLUDE_GROUPS),
    "A": (FACTORY_A_GROUP_MAP, FACTORY_A_EXCLUDE_GROUPS),
}


LABEL_COLS = ["defect_group", "defect_class"]


ROWS = [
    ("ok_conv", 0, 0, 1, 0, "OK", "OK"),
    ("ok_if", 0, 0, 0, 1, "OK", "OK"),
    ("prec_ahss_over_conv", 0, 1, 1, 0, "OK", "OK"),
    ("prec_phs_over_ahss", 1, 1, 0, 0, "OK", "OK"),
    ("map_nugget", 0, 0, 1, 0, "Open/Loose/Small Nugget", "Example Class"),
    ("map_bond", 0, 0, 1, 0, "No/Adhesive Bond", "Adhesive Bond"),
    ("cls_burn_through", 0, 0, 1, 0, "Burnt Spot", "Burn-through"),
    ("cls_surface_melting", 0, 0, 1, 0, "Surface Defect", "Surface Melting"),
    ("excl_location", 0, 0, 1, 0, "Location/Offset", "Offset"),
    ("excl_not_evaluable", 0, 0, 1, 0, "Not Evaluable", "Not Evaluable"),
    ("non_steel", 0, 0, 0, 0, "OK", "OK"),
    ("unlabelled", 0, 0, 1, 0, None, None),
]


ONLY_CLEAN_BATCH_KEEPS = {"non_steel", "unlabelled"}


def frame() -> pd.DataFrame:
    return pd.DataFrame(ROWS, columns=["point", PHS_COL, AHSS_COL, MILD_COL, IF_COL, *LABEL_COLS])


def both_paths(factory: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_map, excluded = FACTORY_RULES[factory]
    curated = apply_factory_filters(frame(), factory, group_map, excluded).set_index("point")
    pooled = clean_batch(frame(), group_map, excluded).set_index("point")
    return curated, pooled


@pytest.mark.parametrize("factory", FACTORY_RULES)
def test_kept_rows_differ_only_by_what_the_whitelist_removes(factory):
    curated, pooled = both_paths(factory)
    excluded_points = {p for p, *_, group, _ in ROWS if group in FACTORY_RULES[factory][1]}

    assert set(curated.index) == {p for p, *_ in ROWS} - excluded_points - ONLY_CLEAN_BATCH_KEEPS
    assert set(pooled.index) == set(curated.index) | ONLY_CLEAN_BATCH_KEEPS


@pytest.mark.parametrize("factory", FACTORY_RULES)
def test_shared_rows_get_the_same_labels(factory):
    curated, pooled = both_paths(factory)
    pd.testing.assert_frame_equal(pooled.loc[curated.index, LABEL_COLS], curated[LABEL_COLS])


def test_label_rules_resolve_as_expected():
    curated, _ = both_paths("B")
    assert curated.loc["map_nugget", "defect_group"] == "Critical Error"
    assert curated.loc["map_bond", "defect_group"] == "Critical Error"
    assert curated.loc["cls_burn_through", "defect_class"] == "Burnt Spot"
    assert curated.loc["cls_surface_melting", "defect_class"] == "Deep Electrode Indentation"


def test_clean_batch_keeps_unlabelled_rows_as_string_none():
    _, pooled = both_paths("B")
    assert pooled.loc["unlabelled", LABEL_COLS].tolist() == ["None", "None"]


def test_missing_steel_columns_stop_the_split_but_not_the_pool_build():
    no_steel = frame().drop(columns=[PHS_COL, AHSS_COL, MILD_COL, IF_COL])
    with pytest.raises(SplitCreationError):
        apply_factory_filters(no_steel.copy(), "B", FACTORY_B_GROUP_MAP, FACTORY_B_EXCLUDE_GROUPS)
    assert len(clean_batch(no_steel, FACTORY_B_GROUP_MAP, FACTORY_B_EXCLUDE_GROUPS)) == len(ROWS)


def test_pool_build_material_precedence_phs_over_ahss_over_conv():
    pooled = consolidate_conv_material(clean_batch(frame(), FACTORY_B_GROUP_MAP, FACTORY_B_EXCLUDE_GROUPS))
    groups = assign_material_group(pooled).set_axis(pooled["point"])
    assert groups["prec_phs_over_ahss"] == "phs"
    assert groups["prec_ahss_over_conv"] == "ahss"
    assert groups["ok_conv"] == "conv_steel"
    assert groups["ok_if"] == "conv_steel"
