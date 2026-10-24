from pathlib import Path

import pytest

from axes.axis3_heterogeneity.core.artifact_layout import (
    MANIFEST_FILE,
    POOLED_SUBDIR,
    manifest_classes,
    proba_column,
    resolve_pooled_dir,
)
from lib.splits import axis3

FOUR_CLASSES = ("a", "b", "c", "d")


def test_resolve_pooled_dir_falls_back_to_pooled_subdir_when_out_dir_is_none() -> None:
    run_dir = Path("/tmp/results/heterogeneity")

    assert resolve_pooled_dir(run_dir, None) == run_dir / POOLED_SUBDIR


def test_resolve_pooled_dir_prefers_an_explicit_out_dir() -> None:
    run_dir = Path("/tmp/results/heterogeneity")

    assert resolve_pooled_dir(run_dir, "/tmp/custom/out") == Path("/tmp/custom/out")


def test_resolve_pooled_dir_treats_an_empty_string_out_dir_as_unset() -> None:
    run_dir = Path("/tmp/results/heterogeneity")

    assert resolve_pooled_dir(run_dir, "") == run_dir / POOLED_SUBDIR


def test_manifest_classes_names_the_file_of_a_broken_manifest(tmp_path) -> None:
    training_base_dir = tmp_path / "dhi"
    training_base_dir.mkdir()
    (training_base_dir / MANIFEST_FILE).write_text("{broken", encoding="utf-8")

    with pytest.raises(ValueError, match=MANIFEST_FILE):
        manifest_classes(tmp_path, ["dhi"], FOUR_CLASSES)


def test_proba_column_names_every_axis3_class_as_in_the_predictions_parquet() -> None:
    assert [proba_column(name) for name in axis3.FOUR_CLASSES] == [
        "proba_OK",
        "proba_Burnt_Spot",
        "proba_Critical_Error",
        "proba_Surface_Defect",
    ]
