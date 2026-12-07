from __future__ import annotations

import pandas as pd

from lib.splits.axis3.pool_build import clean_batch
from lib.splits.factory_data import FACTORY_B_EXCLUDE_GROUPS, FACTORY_B_GROUP_MAP, apply_factory_filters
from lib.splits.sample_identity import (
    AHSS_COL,
    IF_COL,
    MILD_COL,
    PHS_COL,
    assign_material_group,
    consolidate_conv_material,
)

ROWS = [
    ("ok_conv", 0, 0, 1, 0, "OK", "OK"),
    ("ok_if", 0, 0, 0, 1, "OK", "OK"),
    ("prec_ahss_over_conv", 0, 1, 1, 0, "OK", "OK"),
    ("prec_phs_over_ahss", 1, 1, 0, 0, "OK", "OK"),
    ("map_nugget", 0, 0, 1, 0, "Open/Loose/Small Nugget", "Example Class"),
    ("map_bond", 0, 0, 1, 0, "No/Adhesive Bond", "Adhesive Bond"),
    ("cls_burn_through", 0, 0, 1, 0, "Burnt Spot", "Burn-through"),
    ("cls_surface_melting", 0, 0, 1, 0, "Surface Defect", "Surface Melting"),
]


def frame() -> pd.DataFrame:
    return pd.DataFrame(ROWS, columns=["point", PHS_COL, AHSS_COL, MILD_COL, IF_COL, "defect_group", "defect_class"])


def test_label_rules_resolve_as_expected():
    curated = apply_factory_filters(frame(), "B", FACTORY_B_GROUP_MAP, FACTORY_B_EXCLUDE_GROUPS).set_index("point")
    assert curated.loc["map_nugget", "defect_group"] == "Critical Error"
    assert curated.loc["map_bond", "defect_group"] == "Critical Error"
    assert curated.loc["cls_burn_through", "defect_class"] == "Burnt Spot"
    assert curated.loc["cls_surface_melting", "defect_class"] == "Deep Electrode Indentation"


def test_pool_build_material_precedence_phs_over_ahss_over_conv():
    pooled = consolidate_conv_material(clean_batch(frame(), FACTORY_B_GROUP_MAP, FACTORY_B_EXCLUDE_GROUPS))
    groups = assign_material_group(pooled).set_axis(pooled["point"])
    assert groups["prec_phs_over_ahss"] == "phs"
    assert groups["prec_ahss_over_conv"] == "ahss"
    assert groups["ok_conv"] == "conv_steel"
    assert groups["ok_if"] == "conv_steel"
