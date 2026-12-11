"""Per-pool train/test splits, level manifests and invariant checks."""

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from lib.constants import RANDOM_STATE, TEST_SIZE
from lib.logging_setup import get_logger
from lib.splits.axis3.layout import (
    CUTS,
    DEFECT_GROUP_COL,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    POINT_COLUMN,
    POOLS_KIND,
    SAMPLE_ID_COL,
    SPLIT_COL,
    SPLITS_KIND,
    TEST_LABEL,
    THICKNESS_BIN_COL,
    THICKNESS_COL,
    THICKNESS_LABELS,
    TRAIN_LABEL,
    cut_dir,
)
from lib.splits.frozen import make_frozen_split
from lib.splits.sample_identity import MATERIAL_GROUP_COL, MATERIAL_GROUPS

logger = get_logger(__name__)

MANIFEST_COLS = [SAMPLE_ID_COL, MATERIAL_GROUP_COL, THICKNESS_BIN_COL, SPLIT_COL]
INVARIANT3_MIN_CLASS_SAMPLES = 50
INVARIANT3_REL_TOLERANCE = 0.2


class InvariantResult(NamedTuple):
    """Outcome of one split invariant check.

    Attributes
    ----------
    name : str
        Check name.
    violations : list of str
        Messages that fail the check.
    notes : list of str
        Informational messages.
    """

    name: str
    violations: list[str]
    notes: list[str]

    @property
    def ok(self) -> bool:
        """Return True if there are no violations."""
        return not self.violations


def read_pool_metadata(path: Path, bin_col: str) -> pd.DataFrame:
    """Read the split columns of a pool file, renaming the cut's bin column."""
    cols = [SAMPLE_ID_COL, DEFECT_GROUP_COL, POINT_COLUMN, MATERIAL_GROUP_COL, THICKNESS_COL, bin_col]
    return pd.read_parquet(path, columns=cols).rename(columns={bin_col: THICKNESS_BIN_COL})


def split_pool_metadata(meta: pd.DataFrame) -> pd.DataFrame:
    """Add a class-stratified train/test label column to pool metadata."""
    class_codes = pd.factorize(meta[DEFECT_GROUP_COL], sort=True)[0]
    _, test_idx, _ = make_frozen_split(class_codes, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    split = np.full(len(meta), TRAIN_LABEL, dtype=object)
    split[test_idx] = TEST_LABEL
    return meta.assign(**{SPLIT_COL: split})


def build_pool_splits(cut: str) -> dict[tuple[str, str], pd.DataFrame]:
    """Split every pool of one cut, keyed by (material, thickness bin).

    Missing pool files are skipped with a warning.
    """
    bin_col = CUTS[cut]
    labeled_pools = {}
    for material in MATERIAL_GROUPS:
        for tbin in THICKNESS_LABELS:
            path = cut_dir(cut, POOLS_KIND) / f"pool_{material}_{tbin}.parquet"
            if not path.exists():
                logger.warning("Pool %s %s (%s cut) does not exist - no split drawn", material, tbin, cut)
                continue
            labeled = split_pool_metadata(read_pool_metadata(path, bin_col))
            labeled_pools[(material, tbin)] = labeled
            logger.info(
                "Split %s %s (%s cut): %d rows -> %d train / %d test",
                material,
                tbin,
                cut,
                len(labeled),
                int((labeled[SPLIT_COL] == TRAIN_LABEL).sum()),
                int((labeled[SPLIT_COL] == TEST_LABEL).sum()),
            )
    return labeled_pools


def pool_manifest(labeled: pd.DataFrame) -> pd.DataFrame:
    """Return the manifest columns of a labeled pool."""
    return labeled[MANIFEST_COLS].reset_index(drop=True)


def dm_manifests(pool_manifests: dict[tuple[str, str], pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Union the pool manifests per material group (D-M level)."""
    grouped = {}
    for material in MATERIAL_GROUPS:
        parts = [manifest for (mat, _), manifest in pool_manifests.items() if mat == material]
        if parts:
            grouped[material] = pd.concat(parts, ignore_index=True)
    return grouped


def named_manifests(
    pool_manifests: dict[tuple[str, str], pd.DataFrame], dm: dict[str, pd.DataFrame], dhi: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Return all D-LO, D-M and D-HI manifests keyed by name."""
    named = {f"dlo_{material}_{tbin}": manifest for (material, tbin), manifest in pool_manifests.items()}
    named.update({f"dm_{material}": manifest for material, manifest in dm.items()})
    named["dhi"] = dhi
    return named


def write_manifest_pair(manifest: pd.DataFrame, output_dir: Path, stem: str) -> None:
    """Write the train and test rows of a manifest to separate files."""
    for split in (TRAIN_LABEL, TEST_LABEL):
        part = manifest[manifest[SPLIT_COL] == split]
        part.to_parquet(output_dir / f"{stem}_{split}.parquet", index=False)


def write_manifests(
    cut: str,
    pool_manifests: dict[tuple[str, str], pd.DataFrame],
    dm: dict[str, pd.DataFrame],
    dhi: pd.DataFrame,
) -> None:
    """Write the D-LO, D-M and D-HI manifests of one cut."""
    output_dir = cut_dir(cut, SPLITS_KIND)
    output_dir.mkdir(parents=True, exist_ok=True)
    for (material, tbin), manifest in pool_manifests.items():
        write_manifest_pair(manifest, output_dir, f"manifest_{material}_{tbin}")
    for material, manifest in dm.items():
        write_manifest_pair(manifest, output_dir, f"manifest_dm_{material}")
    write_manifest_pair(dhi, output_dir, "manifest_dhi")
    n_files = 2 * (len(pool_manifests) + len(dm) + 1)
    logger.info("Wrote %d split manifests (%s cut) -> %s", n_files, cut, output_dir)


def read_manifest_pair(output_dir: Path, stem: str) -> pd.DataFrame:
    """Read and concatenate the train and test files of a manifest."""
    parts = [pd.read_parquet(output_dir / f"{stem}_{split}.parquet") for split in (TRAIN_LABEL, TEST_LABEL)]
    return pd.concat(parts, ignore_index=True)


def read_manifests_from_disk(
    cut: str, pools: list[tuple[str, str]]
) -> tuple[dict[tuple[str, str], pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame]:
    """Read back the D-LO, D-M and D-HI manifests of one cut."""
    output_dir = cut_dir(cut, SPLITS_KIND)
    pool_disk = {
        (material, tbin): read_manifest_pair(output_dir, f"manifest_{material}_{tbin}") for material, tbin in pools
    }
    dm_disk = {material: read_manifest_pair(output_dir, f"manifest_dm_{material}") for material in MATERIAL_GROUPS}
    dhi_disk = read_manifest_pair(output_dir, "manifest_dhi")
    return pool_disk, dm_disk, dhi_disk


def split_sample_ids(manifest: pd.DataFrame, split: str) -> set[str]:
    """Return the sample ids of one split in a manifest."""
    return set(manifest.loc[manifest[SPLIT_COL] == split, SAMPLE_ID_COL])


def check_test_set_identity(
    pool_manifests: dict[tuple[str, str], pd.DataFrame], dm: dict[str, pd.DataFrame], dhi: pd.DataFrame
) -> InvariantResult:
    """Check that the D-M and D-HI test sets equal the union of D-LO test sets.

    Also flags duplicate sample ids in the D-HI test manifest.
    """
    lo_ids: set[str] = set()
    for manifest in pool_manifests.values():
        lo_ids |= split_sample_ids(manifest, TEST_LABEL)
    dm_ids: set[str] = set()
    for manifest in dm.values():
        dm_ids |= split_sample_ids(manifest, TEST_LABEL)
    dhi_ids = split_sample_ids(dhi, TEST_LABEL)
    n_dhi_test_rows = int((dhi[SPLIT_COL] == TEST_LABEL).sum())

    violations = []
    if dm_ids != lo_ids:
        violations.append(
            f"{LEVEL_DM} test set differs from the {LEVEL_DLO} union in {len(dm_ids ^ lo_ids)} sample_ids"
        )
    if dhi_ids != lo_ids:
        violations.append(
            f"{LEVEL_DHI} test set differs from the {LEVEL_DLO} union in {len(dhi_ids ^ lo_ids)} sample_ids"
        )
    if n_dhi_test_rows != len(dhi_ids):
        violations.append(f"{LEVEL_DHI} test manifest has {n_dhi_test_rows - len(dhi_ids)} duplicate sample_ids")
    return InvariantResult("test_set_identity", violations, [])


def check_train_test_disjoint(manifests: dict[str, pd.DataFrame]) -> InvariantResult:
    """Check that no manifest has a sample id in both train and test."""
    violations = []
    for name, manifest in manifests.items():
        overlap = split_sample_ids(manifest, TRAIN_LABEL) & split_sample_ids(manifest, TEST_LABEL)
        if overlap:
            violations.append(f"{name}: {len(overlap)} sample_ids are in train and test")
    return InvariantResult("train_test_disjoint", violations, [])


def check_class_balance(labeled: pd.DataFrame, pool_name: str) -> InvariantResult:
    """Check that test class shares stay within a relative tolerance of train.

    Classes with fewer than ``INVARIANT3_MIN_CLASS_SAMPLES`` samples only produce
    notes.

    Parameters
    ----------
    labeled : DataFrame
        Pool rows carrying ``SPLIT_COL`` (``TRAIN_LABEL`` or ``TEST_LABEL``)
        and ``DEFECT_GROUP_COL``.
    pool_name : str
        Pool label included in the result name and messages.

    Returns
    -------
    InvariantResult
        Result named ``class_balance[<pool_name>]`` with violations above
        ``INVARIANT3_REL_TOLERANCE`` and notes for classes below
        ``INVARIANT3_MIN_CLASS_SAMPLES``.
    """
    train = labeled[labeled[SPLIT_COL] == TRAIN_LABEL]
    test = labeled[labeled[SPLIT_COL] == TEST_LABEL]
    train_counts = train[DEFECT_GROUP_COL].value_counts()
    test_counts = test[DEFECT_GROUP_COL].value_counts()
    violations, notes = [], []
    for cls, n_class in labeled[DEFECT_GROUP_COL].value_counts().items():
        train_share = int(train_counts.get(cls, 0)) / len(train) if len(train) else 0.0
        test_share = int(test_counts.get(cls, 0)) / len(test) if len(test) else 0.0
        if int(n_class) < INVARIANT3_MIN_CLASS_SAMPLES:
            notes.append(
                f"{pool_name} {cls}: {int(n_class)} samples below the assertion floor "
                f"{INVARIANT3_MIN_CLASS_SAMPLES} (train share {train_share:.4f}, test share {test_share:.4f})"
            )
            continue
        deviation = abs(test_share - train_share) / train_share if train_share else float("inf")
        if deviation > INVARIANT3_REL_TOLERANCE:
            violations.append(
                f"{pool_name} {cls}: test share {test_share:.4f} deviates {deviation:.1%} from train share "
                f"{train_share:.4f} (tolerance {INVARIANT3_REL_TOLERANCE:.0%})"
            )
    return InvariantResult(f"class_balance[{pool_name}]", violations, notes)


def log_invariant_results(results: list[InvariantResult], cut: str) -> bool:
    """Log notes, passes and violations and return True if all checks pass."""
    ok = True
    for result in results:
        for note in result.notes:
            logger.info("Invariant note (%s cut) %s: %s", cut, result.name, note)
        if result.ok:
            logger.info("Invariant ok (%s cut): %s", cut, result.name)
            continue
        ok = False
        for violation in result.violations:
            logger.error("Invariant violated (%s cut) %s: %s", cut, result.name, violation)
    return ok


def singleton_strata_count(labeled: pd.DataFrame) -> int:
    """Return the number of (point, class) strata with one sample."""
    strata = labeled.groupby([POINT_COLUMN, DEFECT_GROUP_COL], observed=True).size()
    return int((strata == 1).sum())


def thickness_stats(part: pd.DataFrame, split: str) -> dict[str, float]:
    """Return min, median and max thickness of one split, rounded."""
    return {
        f"thickness_{stat}_{split}": round(float(getattr(part[THICKNESS_COL], stat)()), 3) if len(part) else 0.0
        for stat in ("min", "median", "max")
    }


def pool_split_summary(labeled: pd.DataFrame) -> dict[str, Any]:
    """Return sizes, point overlap and thickness statistics of a split pool."""
    train = labeled[labeled[SPLIT_COL] == TRAIN_LABEL]
    test = labeled[labeled[SPLIT_COL] == TEST_LABEL]
    train_points = set(train[POINT_COLUMN])
    test_points = set(test[POINT_COLUMN])
    n_singletons = singleton_strata_count(labeled)
    return {
        MATERIAL_GROUP_COL: str(labeled[MATERIAL_GROUP_COL].iloc[0]),
        THICKNESS_BIN_COL: str(labeled[THICKNESS_BIN_COL].iloc[0]),
        "rows_train": len(train),
        "rows_test": len(test),
        "n_points": int(labeled[POINT_COLUMN].nunique()),
        "n_points_train": len(train_points),
        "n_points_test": len(test_points),
        "n_points_both": len(train_points & test_points),
        "n_singleton_strata": n_singletons,
        "singleton_row_share": round(n_singletons / len(labeled), 4) if len(labeled) else 0.0,
        **thickness_stats(train, TRAIN_LABEL),
        **thickness_stats(test, TEST_LABEL),
    }


def pool_datasheet(labeled: pd.DataFrame) -> pd.DataFrame:
    """Return one datasheet row per class with split counts and shares."""
    summary = pool_split_summary(labeled)
    train_counts = labeled[labeled[SPLIT_COL] == TRAIN_LABEL][DEFECT_GROUP_COL].value_counts()
    test_counts = labeled[labeled[SPLIT_COL] == TEST_LABEL][DEFECT_GROUP_COL].value_counts()
    rows = []
    for cls in sorted(labeled[DEFECT_GROUP_COL].unique()):
        n_train = int(train_counts.get(cls, 0))
        n_test = int(test_counts.get(cls, 0))
        rows.append(
            {
                **summary,
                DEFECT_GROUP_COL: cls,
                "n_train": n_train,
                "pct_train": round(n_train / summary["rows_train"] * 100, 3) if summary["rows_train"] else 0.0,
                "n_test": n_test,
                "pct_test": round(n_test / summary["rows_test"] * 100, 3) if summary["rows_test"] else 0.0,
            }
        )
    return pd.DataFrame(rows)


def write_datasheets(cut: str, labeled_pools: dict[tuple[str, str], pd.DataFrame]) -> None:
    """Write one datasheet CSV per pool of a cut."""
    output_dir = cut_dir(cut, SPLITS_KIND)
    output_dir.mkdir(parents=True, exist_ok=True)
    for (material, tbin), labeled in labeled_pools.items():
        pool_datasheet(labeled).to_csv(output_dir / f"datasheet_{material}_{tbin}.csv", index=False)
    logger.info("Wrote %d pool datasheets (%s cut) -> %s", len(labeled_pools), cut, output_dir)


def build_and_check_cut_splits(cut: str) -> bool:
    """Split, write and verify all manifests of one cut.

    Returns True if all invariants hold.
    """
    labeled_pools = build_pool_splits(cut)
    pool_manifests = {pool: pool_manifest(labeled) for pool, labeled in labeled_pools.items()}
    dm = dm_manifests(pool_manifests)
    dhi = pd.concat(list(dm.values()), ignore_index=True)
    write_manifests(cut, pool_manifests, dm, dhi)
    write_datasheets(cut, labeled_pools)
    # test set identity is checked on the written files
    pool_disk, dm_disk, dhi_disk = read_manifests_from_disk(cut, list(labeled_pools.keys()))
    results = [
        check_test_set_identity(pool_disk, dm_disk, dhi_disk),
        check_train_test_disjoint(named_manifests(pool_manifests, dm, dhi)),
        *[check_class_balance(labeled, f"{material}_{tbin}") for (material, tbin), labeled in labeled_pools.items()],
    ]
    return log_invariant_results(results, cut)
