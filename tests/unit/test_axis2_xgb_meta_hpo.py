from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core import xgb_meta_hpo
from axes.axis2_architecture_scaling.core.xgb_meta_hpo import run_hpo, score_grid
from lib.splits.axis2.subsample_creation import subsample_npz_path
from lib.splits.axis2.val_creation import VAL_FILE, val_dir

SEED = 4
N_TRAIN = 8
Y_VAL = np.array([0, 1, 0, 1])
GRID = {"max_depth": [4, 6], "learning_rate": [0.5, 0.25]}


class FakeEstimator:
    def __init__(self, params: dict[str, Any], seed: int) -> None:
        self.params = params
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> FakeEstimator:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.params["max_depth"] == 6 and self.params["learning_rate"] == 0.25:
            return Y_VAL
        return np.zeros(len(X), dtype=int)


@pytest.fixture(autouse=True)
def fake_estimator(monkeypatch: pytest.MonkeyPatch) -> list[tuple[dict[str, Any], int]]:
    built: list[tuple[dict[str, Any], int]] = []

    def build(params: dict[str, Any], seed: int) -> FakeEstimator:
        built.append((params, seed))
        return FakeEstimator(params, seed)

    monkeypatch.setattr(xgb_meta_hpo, "build_xgb_meta_estimator", build)
    return built


def test_score_grid_scores_every_combination_on_the_validation_rows(
    fake_estimator: list[tuple[dict[str, Any], int]], caplog: pytest.LogCaptureFixture
) -> None:
    train_meta = pd.DataFrame({"a": np.arange(N_TRAIN)})
    val_meta = pd.DataFrame({"a": np.arange(len(Y_VAL))})

    with caplog.at_level(logging.INFO, logger="axes.axis2_architecture_scaling.core.xgb_meta_hpo"):
        scores = score_grid(train_meta, np.zeros(N_TRAIN, dtype=int), val_meta, Y_VAL, GRID, SEED)

    assert [params for params, _ in fake_estimator] == [
        {"learning_rate": 0.5, "max_depth": 4},
        {"learning_rate": 0.5, "max_depth": 6},
        {"learning_rate": 0.25, "max_depth": 4},
        {"learning_rate": 0.25, "max_depth": 6},
    ]
    assert {seed for _, seed in fake_estimator} == {SEED}
    assert list(scores.columns) == ["learning_rate", "max_depth", "balanced_accuracy"]
    assert list(scores["balanced_accuracy"]) == [0.5, 0.5, 0.5, 1.0]
    assert caplog.messages[0].startswith(f"[1/4] balanced_accuracy={0.5:.4f} {{")


@pytest.fixture
def hpo_dirs(tmp_path: Path) -> tuple[Path, Path]:
    split_dir = tmp_path / "split"
    axis2_dir = tmp_path / "axis2"
    split_dir.mkdir()
    pd.DataFrame({"a": np.arange(N_TRAIN)}).to_parquet(split_dir / "train_meta.parquet")
    sample_path = subsample_npz_path(xgb_meta_hpo.HPO_TRAIN_SIZE, axis2_dir)
    sample_path.parent.mkdir(parents=True)
    np.savez(
        sample_path,
        X=np.zeros((N_TRAIN, 1, 1)),
        y=np.zeros(N_TRAIN, dtype=int),
        point=np.array(["p"] * N_TRAIN),
        local_indices=np.arange(N_TRAIN),
    )
    val_path = val_dir(axis2_dir) / VAL_FILE
    val_path.parent.mkdir(parents=True)
    np.savez(
        val_path,
        X=np.zeros((len(Y_VAL), 1, 1)),
        y=Y_VAL,
        point=np.array(["p"] * len(Y_VAL)),
        local_indices=np.arange(len(Y_VAL)),
    )
    return split_dir, axis2_dir


def test_run_hpo_writes_scores_and_integer_valued_best_parameters(hpo_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    split_dir, axis2_dir = hpo_dirs
    out_dir = tmp_path / "out" / "hpo"

    best = run_hpo(split_dir, axis2_dir, out_dir, SEED, grid=GRID)

    assert best == {"max_depth": 6, "learning_rate": 0.25}
    assert type(best["max_depth"]) is int
    best_text = (out_dir / "best_params.json").read_text(encoding="utf-8")
    assert json.loads(best_text) == best
    assert list(json.loads(best_text)) == ["max_depth", "learning_rate"]
    assert '"max_depth": 6,' in best_text
    scores = pd.read_csv(out_dir / "grid_scores.csv")
    assert list(scores.columns) == ["learning_rate", "max_depth", "balanced_accuracy"]
    assert list(scores["balanced_accuracy"]) == [0.5, 0.5, 0.5, 1.0]
