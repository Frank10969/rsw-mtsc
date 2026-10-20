from __future__ import annotations

from pathlib import Path


def test_in_context_builder_pins_the_v3_checkpoint():
    from tabpfn.model_loading import ModelSource

    from models.tabpfn.models import build_tabpfn_classifier

    clf = build_tabpfn_classifier()

    assert Path(clf.get_params()["model_path"]).name == ModelSource.get_classifier_v3().default_filename


def test_in_context_builder_overrides_beat_the_v3_defaults():
    from models.tabpfn.models import build_tabpfn_classifier

    clf = build_tabpfn_classifier(random_state=7, device="cpu", n_estimators=3, balance_probabilities=True)

    params = clf.get_params()
    assert params["n_estimators"] == 3
    assert params["random_state"] == 7
    assert params["device"] == "cpu"
    assert params["balance_probabilities"] is True
