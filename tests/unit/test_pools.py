from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib.constants import TEST_SIZE
from lib.splits.axis3.binning import compute_edge_sets, quantile_edges
from lib.splits.axis3.layout import (
    CRITICAL_ERROR_LABEL,
    DEFECT_GROUP_COL,
    GLOBAL_CUT,
    LEVEL_DHI,
    LOCAL_CUT,
    POINT_COLUMN,
    SAMPLE_ID_COL,
    SPLIT_COL,
    TEST_LABEL,
    THICKNESS_BIN_COL,
    THICKNESS_BIN_GLOBAL_COL,
    THICKNESS_BIN_LOCAL_COL,
    THICKNESS_COL,
    THICKNESS_LABELS,
    TRAIN_LABEL,
)
from lib.splits.axis3.pool_build import pool_routes
from lib.splits.axis3.pool_splits import (
    check_test_set_identity,
    check_train_test_disjoint,
    dm_manifests,
    named_manifests,
    pool_manifest,
    split_pool_metadata,
    union_manifest,
)
from lib.splits.sample_identity import (
    AHSS_COL,
    IF_COL,
    MATERIAL_GROUP_COL,
    MATERIAL_GROUPS,
    MILD_COL,
    PHS_COL,
)


def test_quantile_edges_shape_and_bounds():
    values = np.arange(100, dtype=float)
    edges = quantile_edges(values, 2)
    assert edges[0] == -np.inf
    assert edges[-1] == np.inf
    assert len(edges) == 3
    assert edges[1] == pytest.approx(np.quantile(values, 0.5))


def routing_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            SAMPLE_ID_COL: ["b:0", "b:1", "a:0", "a:1"],
            MATERIAL_GROUP_COL: ["conv_steel", "conv_steel", "ahss", "ahss"],
            THICKNESS_BIN_GLOBAL_COL: ["t1", "t1", "t2", "t2"],
            THICKNESS_BIN_LOCAL_COL: ["t2", "t1", "t1", "t2"],
        }
    )


def test_pool_routes_uses_each_cuts_own_bin_column_for_the_pool_key():
    df = routing_frame()
    routes = list(pool_routes(df))

    pool_of = {(cut, sid): key for cut, key, sub in routes for sid in sub[SAMPLE_ID_COL]}

    assert pool_of[(GLOBAL_CUT, "b:0")] == ("conv_steel", "t1")
    assert pool_of[(LOCAL_CUT, "b:0")] == ("conv_steel", "t2")
    assert len({key for cut, key, _ in routes if cut == GLOBAL_CUT}) == 2
    assert len({key for cut, key, _ in routes if cut == LOCAL_CUT}) == 4


def test_local_thickness_edges_follow_each_materials_own_distribution():
    population = pd.DataFrame(
        {
            THICKNESS_COL: np.r_[np.linspace(1, 2, 20), np.linspace(4, 5, 20)],
            PHS_COL: 0,
            AHSS_COL: [0] * 20 + [1] * 20,
            MILD_COL: 1,
            IF_COL: 0,
        }
    )

    global_edges, local_edges = compute_edge_sets(population)

    assert global_edges[1] == pytest.approx(3.0)
    assert {material: edges[1] for material, edges in local_edges.items()} == pytest.approx(
        {"conv_steel": 1.5, "ahss": 4.5}
    )


def pool_metadata_frame(material: str, tbin: str, class_counts: dict[str, int], id_offset: int = 0) -> pd.DataFrame:
    records = [
        {DEFECT_GROUP_COL: cls, POINT_COLUMN: f"{material}_{tbin}_{cls}_{i // 5}"}
        for cls, n in class_counts.items()
        for i in range(n)
    ]
    df = pd.DataFrame(records)
    df[SAMPLE_ID_COL] = [f"b:{id_offset + i}" for i in range(len(df))]
    df[MATERIAL_GROUP_COL] = material
    df[THICKNESS_BIN_COL] = tbin
    df[THICKNESS_COL] = np.linspace(1.0, 2.0, len(df))
    return df


def synthetic_manifest_set() -> tuple[dict, dict, pd.DataFrame]:
    manifests = {}
    id_offset = 0
    for material in MATERIAL_GROUPS:
        for tbin in THICKNESS_LABELS:
            frame = pool_metadata_frame(material, tbin, {"OK": 200, CRITICAL_ERROR_LABEL: 60}, id_offset=id_offset)
            id_offset += len(frame)
            manifests[(material, tbin)] = pool_manifest(split_pool_metadata(frame))
    dm = dm_manifests(manifests)
    return manifests, dm, union_manifest(list(dm.values()))


def test_pool_split_puts_the_test_share_of_every_class_into_test():
    class_counts = {"OK": 500, CRITICAL_ERROR_LABEL: 100, "Burnt Spot": 40}
    labeled = split_pool_metadata(pool_metadata_frame("conv_steel", "t1", class_counts))

    test_rows = labeled[labeled[SPLIT_COL] == TEST_LABEL].groupby(DEFECT_GROUP_COL).size()

    assert test_rows.to_dict() == {cls: round(TEST_SIZE * n) for cls, n in class_counts.items()}


def test_dhi_test_set_is_the_sample_exact_union_of_the_dlo_test_sets():
    manifests, dm, dhi = synthetic_manifest_set()

    def test_ids(manifest: pd.DataFrame) -> set:
        return set(manifest.loc[manifest[SPLIT_COL] == TEST_LABEL, SAMPLE_ID_COL])

    lo_union = set().union(*[test_ids(m) for m in manifests.values()])

    assert test_ids(dhi) == lo_union
    assert set().union(*[test_ids(m) for m in dm.values()]) == lo_union
    assert len(dhi) == sum(len(m) for m in manifests.values())
    for material, manifest in dm.items():
        assert test_ids(manifest) == set().union(
            *[test_ids(m) for (mat, _), m in manifests.items() if mat == material]
        )


def test_test_set_identity_fails_when_the_dhi_test_set_is_incomplete():
    manifests, dm, dhi = synthetic_manifest_set()
    dropped = dhi[dhi[SPLIT_COL] == TEST_LABEL].index[0]

    result = check_test_set_identity(manifests, dm, dhi.drop(index=dropped))

    assert not result.ok
    assert any(LEVEL_DHI in violation for violation in result.violations)


def test_train_test_disjointness_fails_when_a_train_sample_is_also_in_test():
    manifests, dm, dhi = synthetic_manifest_set()
    leaked = manifests[("conv_steel", "t1")]
    leaked_row = leaked[leaked[SPLIT_COL] == TRAIN_LABEL].iloc[[0]].assign(**{SPLIT_COL: TEST_LABEL})
    manifests[("conv_steel", "t1")] = pd.concat([leaked, leaked_row], ignore_index=True)

    result = check_train_test_disjoint(named_manifests(manifests, dm, dhi))

    assert not result.ok
    assert result.violations == ["dlo_conv_steel_t1: 1 sample_ids are in train and test"]
