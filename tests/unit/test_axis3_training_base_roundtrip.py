from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("resource")

from tests.unit.axis3_fakes import write_training_base_tree

N_ROWS = 8
TRAINING_BASE = "dhi"
Y_TRUE = np.array([0, 1, 2, 3, 0, 1, 2, 3])
Y_PRED = np.array([0, 1, 2, 0, 0, 1, 3, 3])
TRAINING_BASE_FILES = {
    "predictions.parquet",
    "predictions_train.parquet",
    "tabpfn_icl_context.npz",
    "manifest.json",
    "metrics.json",
}


def frame(offset: int = 0) -> pd.DataFrame:
    from axes.axis3_heterogeneity.core.training_base_io import predictions_frame

    ids = np.array([f"s{index:02d}" for index in range(offset, offset + N_ROWS)])
    return predictions_frame(ids, Y_TRUE, Y_PRED, np.full((N_ROWS, 4), 0.25))


def write_full_training_base(training_base_dir: Path) -> Path:
    from axes.axis3_heterogeneity.core.training_base_io import confusion_metrics

    context = (pd.DataFrame({"feature": np.arange(N_ROWS, dtype=float)}), Y_TRUE)
    metrics = {"training_base": TRAINING_BASE, **confusion_metrics(Y_TRUE, Y_PRED)}
    return write_training_base_tree(
        training_base_dir,
        frame(),
        manifest={"training_base": TRAINING_BASE, "classes": ["OK", "Not Critical Error", "Critical Error", "Other"]},
        metrics=metrics,
        context=context,
        predictions_train=frame(offset=100),
    )


def test_layout_is_one_directory_with_five_files(tmp_path):
    write_full_training_base(tmp_path / TRAINING_BASE)
    assert {path.name for path in (tmp_path / TRAINING_BASE).iterdir()} == TRAINING_BASE_FILES


def test_evaluate_reads_the_written_predictions_and_train_side(tmp_path):
    from axes.axis3_heterogeneity.core import evaluate

    write_full_training_base(tmp_path / TRAINING_BASE)
    frames = evaluate.load_predictions(tmp_path)
    assert list(frames) == [TRAINING_BASE]
    pd.testing.assert_frame_equal(frames[TRAINING_BASE], frame())
    train = evaluate.load_predictions_train(tmp_path, frames)
    pd.testing.assert_frame_equal(train[TRAINING_BASE], frame(offset=100))


def test_evaluate_skips_a_training_base_without_the_sentinel(tmp_path):
    from axes.axis3_heterogeneity.core import evaluate

    training_base_dir = write_full_training_base(tmp_path / TRAINING_BASE)
    (training_base_dir / "metrics.json").unlink()
    with pytest.raises(FileNotFoundError):
        evaluate.load_predictions(tmp_path)


def test_manifest_classes_reads_the_written_manifest(tmp_path):
    from axes.axis3_heterogeneity.core.artifact_layout import manifest_classes

    write_full_training_base(tmp_path / TRAINING_BASE)
    assert manifest_classes(tmp_path, [TRAINING_BASE], ()) == ("OK", "Not Critical Error", "Critical Error", "Other")
