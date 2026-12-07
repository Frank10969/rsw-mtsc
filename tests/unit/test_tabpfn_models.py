from __future__ import annotations

from pathlib import Path

import pytest
from tabpfn.model_loading import ModelSource

from axes.axis3_heterogeneity.core.training_base import build_training_base_classifier
from lib.constants import RANDOM_STATE
from models.tabpfn.models import build_tabpfn_icl_classifier


@pytest.mark.parametrize(
    "build",
    [build_tabpfn_icl_classifier, lambda: build_training_base_classifier(RANDOM_STATE, "fit_preprocessors")],
    ids=["icl", "training_base"],
)
def test_builders_pin_the_v3_checkpoint_and_balance_probabilities(build):
    params = build().get_params()

    assert Path(params["model_path"]).name == ModelSource.get_classifier_v3().default_filename
    assert params["balance_probabilities"] is True
