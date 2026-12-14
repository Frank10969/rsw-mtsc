from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from axes.axis3_heterogeneity import run_factory_metrics
from axes.axis3_heterogeneity.core.artifact_layout import POOLED_SUBDIR
from axes.axis3_heterogeneity.core.training_base_io import write_training_base_artifacts
from lib.constants import SAMPLE_ID_COLUMN

FACTORY_A_IDS = [f"a:{row}" for row in range(8)]
FACTORY_B_IDS = [f"b:{row}" for row in range(4)]
FACTORY_A_TRUE = [0, 0, 1, 1, 2, 2, 3, 3]
FACTORY_B_TRUE = [0, 1, 2, 3]


def prediction_frame(sample_ids: list[str], y_true: list[int], y_pred: list[int]) -> pd.DataFrame:
    return pd.DataFrame({SAMPLE_ID_COLUMN: sample_ids, "y_true": y_true, "y_pred": y_pred})


def write_base(run_dir: Path, name: str, frame: pd.DataFrame) -> None:
    stub = {"training_base": name}
    write_training_base_artifacts(run_dir / name, frame, stub, stub)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    dhi = pd.concat(
        [
            prediction_frame(FACTORY_B_IDS, FACTORY_B_TRUE, [0, 1, 0, 0]),
            prediction_frame(FACTORY_A_IDS, FACTORY_A_TRUE, [0, 0, 1, 0, 2, 0, 3, 3]),
        ],
        ignore_index=True,
    )
    write_base(root, "dhi", dhi)
    dm_first = pd.concat(
        [
            prediction_frame(FACTORY_A_IDS[:4], FACTORY_A_TRUE[:4], [0, 0, 0, 1]),
            prediction_frame(FACTORY_B_IDS[:2], FACTORY_B_TRUE[:2], [0, 1]),
        ],
        ignore_index=True,
    )
    dm_second = pd.concat(
        [
            prediction_frame(FACTORY_A_IDS[4:], FACTORY_A_TRUE[4:], [2, 2, 3, 3]),
            prediction_frame(FACTORY_B_IDS[2:], FACTORY_B_TRUE[2:], [2, 0]),
        ],
        ignore_index=True,
    )
    write_base(root, "dm_ahss", dm_first)
    write_base(root, "dm_phs", dm_second)
    dlo = pd.concat(
        [
            prediction_frame(FACTORY_A_IDS, FACTORY_A_TRUE, [0, 0, 1, 1, 0, 0, 3, 3]),
            prediction_frame(FACTORY_B_IDS, FACTORY_B_TRUE, [0, 1, 2, 3]),
        ],
        ignore_index=True,
    )
    write_base(root, "dlo_ahss_t1", dlo)
    return root


def test_table_counts_cases_and_scores_balanced_accuracy_per_factory_and_level(run_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "tables"
    run_factory_metrics.main(["--run-dir", str(run_dir), "--out-dir", str(out_dir)])
    table = pd.read_csv(out_dir / f"{run_factory_metrics.FACTORY_TABLE}.csv")

    assert list(table.columns) == ["factory", "level", "n_test", "support_Critical_Error", "balanced_accuracy"]
    assert table[["factory", "level"]].values.tolist() == [
        ["A", "D-HI"],
        ["A", "D-M"],
        ["A", "D-LO"],
        ["B", "D-HI"],
        ["B", "D-M"],
        ["B", "D-LO"],
    ]
    assert table["n_test"].tolist() == [8, 8, 8, 4, 4, 4]
    assert table["support_Critical_Error"].tolist() == [2, 2, 2, 1, 1, 1]
    assert table["balanced_accuracy"].tolist() == pytest.approx([3 / 4, 7 / 8, 3 / 4, 1 / 2, 3 / 4, 1])


def test_sample_ids_without_factory_prefix_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / "run"
    write_base(root, "dhi", prediction_frame(["0", "1"], [0, 1], [0, 1]))

    with pytest.raises(ValueError, match="factory prefix"):
        run_factory_metrics.main(["--run-dir", str(root), "--out-dir", str(tmp_path / "tables")])


def test_table_goes_to_the_pooled_folder_of_the_run_by_default(run_dir: Path) -> None:
    run_factory_metrics.main(["--run-dir", str(run_dir)])

    assert (run_dir / POOLED_SUBDIR / f"{run_factory_metrics.FACTORY_TABLE}.csv").is_file()
