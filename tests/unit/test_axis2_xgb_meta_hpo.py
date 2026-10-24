from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid

from axes.axis2_architecture_scaling import run_xgb_meta_hpo
from axes.axis2_architecture_scaling.core import xgb_meta_hpo
from axes.axis2_architecture_scaling.core.xgb_meta_hpo import (
    BEST_PARAMS_FILE,
    GRID_SCORES_FILE,
    HPO_TRAIN_SIZE,
    PARAM_GRID,
    SCORE_COLUMN,
    run_hpo,
)
from lib.constants import RANDOM_STATE
from tests.unit.axis2_fakes import HPO_FRAME_ROWS, HPO_LABEL_COLUMN, HPO_TRAIN_ROWS, write_hpo_inputs

GRID_SIZE = 288
WINNING_DEPTH = 8
SMALL_GRID = {"max_depth": [2, 3], "n_estimators": [5]}


class RecordingDepthEstimator:
    def __init__(self, params: dict, seed: int) -> None:
        self.params = params
        self.seed = seed
        self.calls: list[tuple[str, int]] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RecordingDepthEstimator:
        self.calls.append(("fit", len(X)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.calls.append(("predict", len(X)))
        if self.params["max_depth"] == WINNING_DEPTH:
            return X[HPO_LABEL_COLUMN].to_numpy()
        return np.zeros(len(X), dtype=np.int64)


def test_param_grid_spans_288_combinations():
    assert len(ParameterGrid(PARAM_GRID)) == GRID_SIZE


def test_cli_fits_each_combination_once_on_train_and_scores_on_val(tmp_path, monkeypatch):
    split_dir, axis2_dir = write_hpo_inputs(tmp_path, HPO_TRAIN_SIZE)
    built: list[RecordingDepthEstimator] = []

    def build(params: dict, seed: int) -> RecordingDepthEstimator:
        built.append(RecordingDepthEstimator(params, seed))
        return built[-1]

    monkeypatch.setattr(xgb_meta_hpo, "build_xgb_meta_estimator", build)
    out_dir = tmp_path / "hpo"

    run_xgb_meta_hpo.main(["--split-dir", str(split_dir), "--axis2-dir", str(axis2_dir), "--out-dir", str(out_dir)])

    best = json.loads((out_dir / BEST_PARAMS_FILE).read_text(encoding="utf-8"))
    assert best["max_depth"] == WINNING_DEPTH
    assert set(best) == set(PARAM_GRID)
    scores = pd.read_csv(out_dir / GRID_SCORES_FILE)
    assert len(scores) == GRID_SIZE
    assert scores[SCORE_COLUMN].max() == pytest.approx(1.0)
    assert scores.loc[scores["max_depth"] != WINNING_DEPTH, SCORE_COLUMN].max() < 1.0
    n_val = HPO_FRAME_ROWS - HPO_TRAIN_ROWS
    assert [estimator.calls for estimator in built] == [[("fit", HPO_TRAIN_ROWS), ("predict", n_val)]] * GRID_SIZE


@pytest.mark.usefixtures("empty_exclusions")
def test_run_hpo_with_xgboost_writes_params_of_the_grid(tmp_path):
    split_dir, axis2_dir = write_hpo_inputs(tmp_path, HPO_TRAIN_SIZE)
    out_dir = tmp_path / "hpo"

    best = run_hpo(split_dir, axis2_dir, out_dir, RANDOM_STATE, grid=SMALL_GRID)

    assert best in list(ParameterGrid(SMALL_GRID))
    assert json.loads((out_dir / BEST_PARAMS_FILE).read_text(encoding="utf-8")) == best
    scores = pd.read_csv(out_dir / GRID_SCORES_FILE)
    assert len(scores) == len(ParameterGrid(SMALL_GRID))
    assert scores[SCORE_COLUMN].between(0.0, 1.0).all()
