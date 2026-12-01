from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib.constants import TEST_SIZE
from lib.splits.axis3 import pool_build
from lib.splits.axis3.binning import (
    assign_local_thickness_bins,
    compute_local_thickness_edges,
    quantile_edges,
)
from lib.splits.axis3.layout import (
    CRITICAL_ERROR_LABEL,
    CUTS,
    DEFECT_GROUP_COL,
    GLOBAL_CUT,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    LOCAL_CUT,
    N_THICKNESS_BINS,
    POINT_COLUMN,
    SAMPLE_ID_COL,
    SPLIT_COL,
    SPLITS_KIND,
    TEST_LABEL,
    THICKNESS_BIN_COL,
    THICKNESS_BIN_GLOBAL_COL,
    THICKNESS_BIN_LOCAL_COL,
    THICKNESS_COL,
    THICKNESS_LABELS,
    TRAIN_LABEL,
    cut_dir,
)
from lib.splits.axis3.materialize import materialize_cut_levels, reconcile_row_count
from lib.splits.axis3.pool_build import pool_routes
from lib.splits.axis3.pool_splits import (
    INVARIANT3_MIN_CLASS_SAMPLES,
    MANIFEST_COLS,
    check_class_balance,
    check_test_set_identity,
    check_train_test_disjoint,
    dm_manifests,
    named_manifests,
    pool_datasheet,
    pool_manifest,
    split_pool_metadata,
    union_manifest,
    write_manifests,
)
from lib.splits.axis3.pool_stats import build_report_from_frame, level_impurities
from lib.splits.sample_identity import MATERIAL_GROUP_COL, MATERIAL_GROUPS


def synthetic_pool_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    conv_thickness = np.concatenate([rng.uniform(1.0, 1.5, 60), rng.uniform(1.5, 2.0, 60)])
    ahss_thickness = np.concatenate([rng.uniform(4.0, 4.5, 40), rng.uniform(4.5, 5.0, 40)])
    thickness = np.concatenate([conv_thickness, ahss_thickness])
    material_group = ["conv_steel"] * len(conv_thickness) + ["ahss"] * len(ahss_thickness)
    n = len(thickness)
    defect_group = ["OK"] * n
    point = [f"p{i}" for i in range(n)]
    return pd.DataFrame(
        {
            MATERIAL_GROUP_COL: material_group,
            THICKNESS_COL: thickness,
            DEFECT_GROUP_COL: defect_group,
            POINT_COLUMN: point,
        }
    )


def test_quantile_edges_shape_and_bounds():
    values = np.arange(100, dtype=float)
    edges = quantile_edges(values, 2)
    assert edges[0] == -np.inf
    assert edges[-1] == np.inf
    assert len(edges) == 3
    assert edges[1] == pytest.approx(np.quantile(values, 0.5))


def test_local_edges_differ_from_global_for_distinct_group_distributions():
    df = synthetic_pool_frame()
    global_edges = quantile_edges(df[THICKNESS_COL].to_numpy(), N_THICKNESS_BINS)
    local_edges = compute_local_thickness_edges(df, N_THICKNESS_BINS)

    assert set(local_edges) == {"conv_steel", "ahss"}
    assert local_edges["conv_steel"] != global_edges
    assert local_edges["ahss"] != global_edges
    assert local_edges["conv_steel"] != local_edges["ahss"]


def test_build_report_from_frame_row_counts_match_input_for_global_and_local_cut():
    df = synthetic_pool_frame()
    n_rows = len(df)

    global_edges = quantile_edges(df[THICKNESS_COL].to_numpy(), N_THICKNESS_BINS)
    df["thickness_bin_global"] = pd.cut(df[THICKNESS_COL], bins=global_edges, labels=THICKNESS_LABELS).astype(str)
    local_edges = compute_local_thickness_edges(df, N_THICKNESS_BINS)
    df["thickness_bin_local"] = assign_local_thickness_bins(df, local_edges)

    global_report = build_report_from_frame(df, "thickness_bin_global")
    local_report = build_report_from_frame(df, "thickness_bin_local")

    assert int(global_report["rows"].sum()) == n_rows
    assert int(local_report["rows"].sum()) == n_rows
    assert len(global_report) == len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)
    assert len(local_report) == len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)


def test_build_report_from_frame_empty_pool_has_zeroed_shape():
    df = synthetic_pool_frame()
    df[THICKNESS_BIN_COL] = "t1"
    report = build_report_from_frame(df, THICKNESS_BIN_COL)

    empty_row = report[(report["material_group"] == "phs") & (report["thickness_bin"] == "t1")].iloc[0]
    assert empty_row["rows"] == 0
    assert empty_row["n_points"] == 0
    assert empty_row["critical_error_count"] == 0
    assert empty_row["critical_error_pct"] == 0.0
    assert empty_row["n_OK"] == 0
    assert empty_row["pct_OK"] == 0.0


def make_group_frame(n_ok: int, n_ce: int) -> pd.DataFrame:
    n = n_ok + n_ce
    return pd.DataFrame(
        {
            MATERIAL_GROUP_COL: ["conv_steel"] * n,
            THICKNESS_COL: np.linspace(1.0, 2.0, n),
            DEFECT_GROUP_COL: ["OK"] * n_ok + [CRITICAL_ERROR_LABEL] * n_ce,
            POINT_COLUMN: [f"p{i}" for i in range(n)],
        }
    )


def test_build_report_reads_pools_from_disk_unchanged(tmp_path):
    from lib.splits.axis3 import pool_stats

    conv_t1 = make_group_frame(n_ok=8, n_ce=2)
    conv_t1[[DEFECT_GROUP_COL, THICKNESS_COL, POINT_COLUMN]].to_parquet(tmp_path / "pool_conv_steel_t1.parquet")

    ahss_t2 = make_group_frame(n_ok=5, n_ce=0)
    ahss_t2[[DEFECT_GROUP_COL, THICKNESS_COL, POINT_COLUMN]].to_parquet(tmp_path / "pool_ahss_t2.parquet")

    report = pool_stats.build_report(tmp_path)

    assert len(report) == len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)
    conv_row = report[(report["material_group"] == "conv_steel") & (report["thickness_bin"] == "t1")].iloc[0]
    assert conv_row["rows"] == 10
    assert conv_row["critical_error_count"] == 2
    assert conv_row["n_points"] == 10

    ahss_row = report[(report["material_group"] == "ahss") & (report["thickness_bin"] == "t2")].iloc[0]
    assert ahss_row["rows"] == 5
    assert ahss_row["critical_error_count"] == 0

    missing_row = report[(report["material_group"] == "phs") & (report["thickness_bin"] == "t1")].iloc[0]
    assert missing_row["rows"] == 0
    assert missing_row["n_OK"] == 0


def test_both_bin_columns_label_the_same_rows_from_their_own_edge_sets():
    df = synthetic_pool_frame()
    global_edges = quantile_edges(df[THICKNESS_COL].to_numpy(), N_THICKNESS_BINS)
    df[THICKNESS_BIN_GLOBAL_COL] = pd.cut(df[THICKNESS_COL], bins=global_edges, labels=THICKNESS_LABELS).astype(str)
    local_edges = compute_local_thickness_edges(df, N_THICKNESS_BINS)
    df[THICKNESS_BIN_LOCAL_COL] = assign_local_thickness_bins(df, local_edges)

    assert set(df[THICKNESS_BIN_GLOBAL_COL]) <= set(THICKNESS_LABELS)
    assert set(df[THICKNESS_BIN_LOCAL_COL]) <= set(THICKNESS_LABELS)
    ahss = df[df[MATERIAL_GROUP_COL] == "ahss"]
    assert set(ahss[THICKNESS_BIN_GLOBAL_COL]) == {"t2"}
    assert set(ahss[THICKNESS_BIN_LOCAL_COL]) == {"t1", "t2"}


def routing_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            SAMPLE_ID_COL: ["b:0", "b:1", "a:0", "a:1"],
            MATERIAL_GROUP_COL: ["conv_steel", "conv_steel", "ahss", "ahss"],
            THICKNESS_BIN_GLOBAL_COL: ["t1", "t1", "t2", "t2"],
            THICKNESS_BIN_LOCAL_COL: ["t2", "t1", "t1", "t2"],
        }
    )


def test_pool_routes_sends_every_row_into_exactly_one_pool_per_cut():
    df = routing_frame()
    routes = list(pool_routes(df))

    assert {cut for cut, _, _ in routes} == set(CUTS)
    for cut in CUTS:
        routed_ids = [sid for v, _, sub in routes if v == cut for sid in sub[SAMPLE_ID_COL]]
        assert sorted(routed_ids) == sorted(df[SAMPLE_ID_COL])


def test_pool_routes_uses_each_cuts_own_bin_column_for_the_pool_key():
    df = routing_frame()
    routes = list(pool_routes(df))

    pool_of = {(cut, sid): key for cut, key, sub in routes for sid in sub[SAMPLE_ID_COL]}

    assert pool_of[(GLOBAL_CUT, "b:0")] == ("conv_steel", "t1")
    assert pool_of[(LOCAL_CUT, "b:0")] == ("conv_steel", "t2")
    assert len({key for cut, key, _ in routes if cut == GLOBAL_CUT}) == 2
    assert len({key for cut, key, _ in routes if cut == LOCAL_CUT}) == 4


def pool_metadata_frame(
    material: str,
    tbin: str,
    class_counts: dict[str, int],
    welds_per_point: int = 5,
    id_offset: int = 0,
) -> pd.DataFrame:
    records = [
        {DEFECT_GROUP_COL: cls, POINT_COLUMN: f"{material}_{tbin}_{cls}_{i // welds_per_point}"}
        for cls, n in class_counts.items()
        for i in range(n)
    ]
    df = pd.DataFrame(records)
    df[SAMPLE_ID_COL] = [f"b:{id_offset + i}" for i in range(len(df))]
    df[MATERIAL_GROUP_COL] = material
    df[THICKNESS_BIN_COL] = tbin
    df[THICKNESS_COL] = np.linspace(1.0, 2.0, len(df))
    return df


def labeled_split_frame(
    train_counts: dict[str, int],
    test_counts: dict[str, int],
    material: str = "conv_steel",
    tbin: str = "t1",
) -> pd.DataFrame:
    records = [
        {DEFECT_GROUP_COL: cls, SPLIT_COL: split}
        for split, counts in ((TRAIN_LABEL, train_counts), (TEST_LABEL, test_counts))
        for cls, n in counts.items()
        for _ in range(n)
    ]
    df = pd.DataFrame(records)
    df[SAMPLE_ID_COL] = [f"b:{i}" for i in range(len(df))]
    df[POINT_COLUMN] = [f"p{i // 4}" for i in range(len(df))]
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


def test_pool_split_is_roughly_80_20_and_train_test_disjoint():
    labeled = split_pool_metadata(pool_metadata_frame("conv_steel", "t1", {"OK": 500, CRITICAL_ERROR_LABEL: 100}))

    train_ids = set(labeled.loc[labeled[SPLIT_COL] == TRAIN_LABEL, SAMPLE_ID_COL])
    test_ids = set(labeled.loc[labeled[SPLIT_COL] == TEST_LABEL, SAMPLE_ID_COL])

    assert len(train_ids) + len(test_ids) == len(labeled)
    assert not (train_ids & test_ids)
    assert len(test_ids) / len(labeled) == pytest.approx(TEST_SIZE, abs=0.02)


def test_singleton_point_class_strata_are_split_like_any_other_row():
    multi = pool_metadata_frame("conv_steel", "t1", {"OK": 200}, welds_per_point=5)
    singletons = pool_metadata_frame("conv_steel", "t1", {"Burnt Spot": 12}, welds_per_point=1, id_offset=500)
    labeled = split_pool_metadata(pd.concat([multi, singletons], ignore_index=True))

    singleton_test_ids = set(singletons[SAMPLE_ID_COL]) & set(
        labeled.loc[labeled[SPLIT_COL] == TEST_LABEL, SAMPLE_ID_COL]
    )

    assert singleton_test_ids
    assert pool_datasheet(labeled)["n_singleton_strata"].iloc[0] == len(singletons)


def test_split_pool_metadata_gives_the_rare_singleton_class_a_test_share():
    common = pool_metadata_frame("conv_steel", "t1", {"OK": 200}, welds_per_point=5)
    rare = pool_metadata_frame("conv_steel", "t1", {CRITICAL_ERROR_LABEL: 15}, welds_per_point=1, id_offset=500)
    labeled = split_pool_metadata(pd.concat([common, rare], ignore_index=True))

    for cls in ("OK", CRITICAL_ERROR_LABEL):
        test_share = (labeled.loc[labeled[DEFECT_GROUP_COL] == cls, SPLIT_COL] == TEST_LABEL).mean()
        assert test_share == pytest.approx(TEST_SIZE, abs=0.02)

    rare_test_rows = labeled[(labeled[DEFECT_GROUP_COL] == CRITICAL_ERROR_LABEL) & (labeled[SPLIT_COL] == TEST_LABEL)]
    assert len(rare_test_rows) >= 1


def test_manifest_carries_only_the_identification_columns():
    labeled = split_pool_metadata(pool_metadata_frame("ahss", "t2", {"OK": 100}))
    manifest = pool_manifest(labeled)

    assert list(manifest.columns) == MANIFEST_COLS
    assert set(manifest[SPLIT_COL]) == {TRAIN_LABEL, TEST_LABEL}
    assert set(manifest[MATERIAL_GROUP_COL]) == {"ahss"}
    assert set(manifest[THICKNESS_BIN_COL]) == {"t2"}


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


def test_test_set_identity_holds_for_bottom_up_manifests():
    manifests, dm, dhi = synthetic_manifest_set()

    result = check_test_set_identity(manifests, dm, dhi)

    assert result.ok
    assert result.violations == []


def test_test_set_identity_fails_when_the_dhi_test_set_is_incomplete():
    manifests, dm, dhi = synthetic_manifest_set()
    dropped = dhi[dhi[SPLIT_COL] == TEST_LABEL].index[0]

    result = check_test_set_identity(manifests, dm, dhi.drop(index=dropped))

    assert not result.ok
    assert any(LEVEL_DHI in violation for violation in result.violations)


def test_train_test_disjointness_holds_for_drawn_splits():
    manifests, dm, dhi = synthetic_manifest_set()

    result = check_train_test_disjoint(named_manifests(manifests, dm, dhi))

    assert result.ok
    assert result.violations == []


def test_train_test_disjointness_fails_when_a_train_sample_is_also_in_test():
    manifests, dm, dhi = synthetic_manifest_set()
    leaked = manifests[("conv_steel", "t1")]
    leaked_row = leaked[leaked[SPLIT_COL] == TRAIN_LABEL].iloc[[0]].assign(**{SPLIT_COL: TEST_LABEL})
    manifests[("conv_steel", "t1")] = pd.concat([leaked, leaked_row], ignore_index=True)

    result = check_train_test_disjoint(named_manifests(manifests, dm, dhi))

    assert not result.ok
    assert result.violations == ["dlo_conv_steel_t1: 1 sample_ids are in train and test"]


def test_class_balance_passes_just_inside_the_relative_tolerance():
    labeled = labeled_split_frame({"OK": 900, "Burnt Spot": 100}, {"OK": 881, "Burnt Spot": 119})

    result = check_class_balance(labeled, "conv_steel_t1")

    assert result.ok
    assert result.notes == []


def test_class_balance_fails_just_outside_the_relative_tolerance():
    labeled = labeled_split_frame({"OK": 900, "Burnt Spot": 100}, {"OK": 879, "Burnt Spot": 121})

    result = check_class_balance(labeled, "conv_steel_t1")

    assert not result.ok
    assert any("Burnt Spot" in violation for violation in result.violations)


def test_class_balance_only_logs_classes_below_the_sample_floor():
    below_floor = INVARIANT3_MIN_CLASS_SAMPLES - 1
    labeled = labeled_split_frame({"OK": 960, "Burnt Spot": 40}, {"OK": 991, "Burnt Spot": below_floor - 40})

    result = check_class_balance(labeled, "conv_steel_t1")

    assert int((labeled[DEFECT_GROUP_COL] == "Burnt Spot").sum()) == below_floor
    assert result.ok
    assert len(result.notes) == 1
    assert "Burnt Spot" in result.notes[0]


def test_class_balance_asserts_from_the_sample_floor_upwards():
    labeled = labeled_split_frame(
        {"OK": 960, "Burnt Spot": 40}, {"OK": 990, "Burnt Spot": INVARIANT3_MIN_CLASS_SAMPLES - 40}
    )

    result = check_class_balance(labeled, "conv_steel_t1")

    assert int((labeled[DEFECT_GROUP_COL] == "Burnt Spot").sum()) == INVARIANT3_MIN_CLASS_SAMPLES
    assert not result.ok
    assert result.notes == []


def test_pool_datasheet_class_counts_sum_to_the_split_sizes():
    labeled = labeled_split_frame({"OK": 80, CRITICAL_ERROR_LABEL: 20}, {"OK": 16, CRITICAL_ERROR_LABEL: 4})

    sheet = pool_datasheet(labeled)

    assert len(sheet) == 2
    assert int(sheet["n_train"].sum()) == 100
    assert int(sheet["n_test"].sum()) == 20
    assert sheet["pct_train"].sum() == pytest.approx(100.0)
    assert sheet["pct_test"].sum() == pytest.approx(100.0)
    assert set(sheet["rows_train"]) == {100}
    assert set(sheet["rows_test"]) == {20}


def test_pool_datasheet_reports_point_overlap_and_thickness_range_per_split():
    labeled = split_pool_metadata(pool_metadata_frame("conv_steel", "t1", {"OK": 300, CRITICAL_ERROR_LABEL: 100}))

    sheet = pool_datasheet(labeled).iloc[0]

    assert sheet["n_points"] == labeled[POINT_COLUMN].nunique()
    assert sheet["n_points_both"] > 0
    assert sheet["n_singleton_strata"] == 0
    assert sheet["thickness_min_train"] <= sheet["thickness_median_train"] <= sheet["thickness_max_train"]
    assert sheet["thickness_min_test"] <= sheet["thickness_median_test"] <= sheet["thickness_max_test"]


def test_write_manifests_creates_a_train_and_a_test_file_per_level(tmp_path, monkeypatch):
    from lib.splits.axis3 import layout as axis3_layout
    from lib.splits.axis3 import pool_splits

    monkeypatch.setattr(axis3_layout, "axis3_dir", lambda: tmp_path)
    manifests, dm, dhi = synthetic_manifest_set()

    pool_splits.write_manifests(GLOBAL_CUT, manifests, dm, dhi)

    written = sorted(p.name for p in (tmp_path / GLOBAL_CUT / SPLITS_KIND).glob("*.parquet"))
    assert len(written) == 2 * (len(manifests) + len(dm) + 1)
    assert "manifest_conv_steel_t1_train.parquet" in written
    assert "manifest_dm_conv_steel_test.parquet" in written
    assert "manifest_dhi_test.parquet" in written
    reread = pd.read_parquet(tmp_path / GLOBAL_CUT / SPLITS_KIND / "manifest_dhi_test.parquet")
    assert set(reread[SPLIT_COL]) == {TEST_LABEL}
    assert list(reread.columns) == MANIFEST_COLS


def test_level_impurities_drop_from_root_to_zero_at_dlo():
    report = pd.DataFrame(
        [
            {MATERIAL_GROUP_COL: material, THICKNESS_BIN_COL: tbin, "rows": 100}
            for material in MATERIAL_GROUPS
            for tbin in THICKNESS_LABELS
        ]
    )

    impurities = level_impurities(report)

    n_pools = len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)
    assert impurities[LEVEL_DHI] == pytest.approx(1 - n_pools * (1 / n_pools) ** 2)
    assert impurities[LEVEL_DM] == pytest.approx(1 - len(THICKNESS_LABELS) * (1 / len(THICKNESS_LABELS)) ** 2)
    assert impurities[LEVEL_DLO] == 0.0


def test_reconcile_row_count_detects_mismatch():
    assert reconcile_row_count(10, 10, "ok-case") is True
    assert reconcile_row_count(9, 10, "mismatch-case") is False


def synthetic_pool(material: str, tbin: str, id_prefix: str, n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            SAMPLE_ID_COL: [f"{id_prefix}:{i}" for i in range(n)],
            MATERIAL_GROUP_COL: material,
            THICKNESS_BIN_COL: tbin,
            "value": np.arange(n),
        }
    )


def synthetic_pool_manifest(pool_frame: pd.DataFrame, n_test: int = 4) -> pd.DataFrame:
    n = len(pool_frame)
    split = [TRAIN_LABEL] * (n - n_test) + [TEST_LABEL] * n_test
    return pool_frame[[SAMPLE_ID_COL, MATERIAL_GROUP_COL, THICKNESS_BIN_COL]].assign(**{SPLIT_COL: split})


def write_synthetic_cut(cut: str) -> tuple[dict, dict, pd.DataFrame]:
    cut_dir(cut, "pools").mkdir(parents=True, exist_ok=True)
    pool_manifests = {}
    for pool_index, (material, tbin) in enumerate((m, t) for m in MATERIAL_GROUPS for t in THICKNESS_LABELS):
        pool = synthetic_pool(material, tbin, id_prefix=f"b{pool_index}")
        pool.to_parquet(cut_dir(cut, "pools") / f"pool_{material}_{tbin}.parquet", index=False)
        pool_manifests[(material, tbin)] = synthetic_pool_manifest(pool)

    dm = dm_manifests(pool_manifests)
    dhi = union_manifest(list(dm.values()))
    write_manifests(cut, pool_manifests, dm, dhi)
    return pool_manifests, dm, dhi


def test_materialize_cut_levels_end_to_end(tmp_path, monkeypatch):
    from lib.splits.axis3 import layout as axis3_layout

    monkeypatch.setattr(axis3_layout, "axis3_dir", lambda: tmp_path)
    cut = GLOBAL_CUT
    _, dm, dhi = write_synthetic_cut(cut)

    ok = materialize_cut_levels(cut)

    assert ok is True
    for material in MATERIAL_GROUPS:
        for split in (TRAIN_LABEL, TEST_LABEL):
            expected_len = int((dm[material][SPLIT_COL] == split).sum())
            out = pd.read_parquet(cut_dir(cut, "dm") / f"{material}_{split}.parquet")
            assert len(out) == expected_len
            assert list(out.columns) == [SAMPLE_ID_COL, MATERIAL_GROUP_COL, THICKNESS_BIN_COL, "value"]

    for split in (TRAIN_LABEL, TEST_LABEL):
        expected_len = int((dhi[SPLIT_COL] == split).sum())
        out = pd.read_parquet(cut_dir(cut, "dhi") / f"{split}.parquet")
        assert len(out) == expected_len

    dhi_train = pd.read_parquet(cut_dir(cut, "dhi") / f"{TRAIN_LABEL}.parquet")
    dm_train_union = pd.concat(
        [pd.read_parquet(cut_dir(cut, "dm") / f"{material}_{TRAIN_LABEL}.parquet") for material in MATERIAL_GROUPS],
        ignore_index=True,
    )
    assert sorted(dhi_train[SAMPLE_ID_COL]) == sorted(dm_train_union[SAMPLE_ID_COL])


def test_materialize_cut_levels_returns_false_when_manifest_and_pool_disagree(tmp_path, monkeypatch):
    from lib.splits.axis3 import layout as axis3_layout

    monkeypatch.setattr(axis3_layout, "axis3_dir", lambda: tmp_path)
    cut = GLOBAL_CUT
    write_synthetic_cut(cut)

    manifest_path = cut_dir(cut, SPLITS_KIND) / f"manifest_dm_{MATERIAL_GROUPS[0]}_{TEST_LABEL}.parquet"
    tampered = pd.read_parquet(manifest_path)
    bogus_row = tampered.iloc[[0]].assign(**{SAMPLE_ID_COL: "bogus:not-in-any-pool"})
    pd.concat([tampered, bogus_row], ignore_index=True).to_parquet(manifest_path, index=False)

    ok = materialize_cut_levels(cut)

    assert ok is False


def test_identity_check_reads_manifests_from_disk_and_catches_a_tampered_dhi_file(tmp_path, monkeypatch):
    from lib.splits.axis3 import layout as axis3_layout
    from lib.splits.axis3 import pool_splits

    monkeypatch.setattr(axis3_layout, "axis3_dir", lambda: tmp_path)
    cut = GLOBAL_CUT
    write_synthetic_cut(cut)
    pools = [(material, tbin) for material in MATERIAL_GROUPS for tbin in THICKNESS_LABELS]

    pool_disk, dm_disk, dhi_disk = pool_splits.read_manifests_from_disk(cut, pools)
    assert pool_splits.check_test_set_identity(pool_disk, dm_disk, dhi_disk).ok

    dhi_path = cut_dir(cut, SPLITS_KIND) / f"manifest_dhi_{TEST_LABEL}.parquet"
    tampered = pd.read_parquet(dhi_path)
    tampered.loc[tampered.index[0], SAMPLE_ID_COL] = "bogus:tampered-on-disk"
    tampered.to_parquet(dhi_path, index=False)

    pool_disk, dm_disk, dhi_disk = pool_splits.read_manifests_from_disk(cut, pools)
    assert not pool_splits.check_test_set_identity(pool_disk, dm_disk, dhi_disk).ok


def factory_parquet_row(resistance_values: list[list[float]]) -> pd.DataFrame:
    from lib.splits.sample_identity import RAW_MATERIAL_COLS

    n = len(resistance_values)
    data: dict[str, object] = {
        col: [1 if idx == 2 else 0 for _ in range(n)] for idx, col in enumerate(RAW_MATERIAL_COLS)
    }
    data.update(
        {
            "resistance": resistance_values,
            "displacement": [[0.5, 0.5] for _ in range(n)],
            "force": [[1.0, 1.0] for _ in range(n)],
            THICKNESS_COL: [1.5] * n,
            DEFECT_GROUP_COL: ["OK"] * n,
            "defect_class": ["OK"] * n,
            POINT_COLUMN: [f"p{i}" for i in range(n)],
        }
    )
    return pd.DataFrame(data)


def test_build_pools_streaming_closes_writers_on_error(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    from lib.splits.axis3 import layout as axis3_layout

    b_path = tmp_path / "b.parquet"
    a_path = tmp_path / "a.parquet"
    factory_parquet_row([[1.0, 2.0]]).to_parquet(b_path, index=False)
    factory_parquet_row([[1.0, 2.0], [1.0]]).to_parquet(a_path, index=False)

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FACTORY_B_FILE", str(b_path))
    monkeypatch.setenv("FACTORY_A_FILE", str(a_path))
    monkeypatch.setattr(axis3_layout, "axis3_dir", lambda: tmp_path / "axis3")

    with pytest.raises(ValueError) as exc_info:
        pool_build.build_pools_streaming(
            global_edges=[-np.inf, 2.0, np.inf],
            local_edges={"conv_steel": [-np.inf, 2.0, np.inf]},
            whitelist={"b:0", "a:0", "a:1"},
        )

    assert exc_info.value is not None
    written = cut_dir(GLOBAL_CUT, "pools") / "pool_conv_steel_t1.parquet"
    assert written.exists()
    table = pq.read_table(written)
    assert table.num_rows == 1
