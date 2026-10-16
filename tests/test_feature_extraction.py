from __future__ import annotations

import numpy as np
import pytest


def test_canonical_extract_catch22_returns_features_and_names():
    pytest.importorskip("pycatch22")
    from lib.feature_extraction import extract_catch22

    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 3, 60)).astype(np.float64)
    features, names = extract_catch22(X, channel_names=["a", "b", "c"])
    assert features.shape == (4, 3 * 22)
    assert len(names) == 3 * 22
    assert names[0] == "a_DN_HistogramMode_5"
    assert names[22] == "b_DN_HistogramMode_5"


def test_catch22_feature_names_are_pinned():
    from lib.feature_extraction import N_CATCH22_FEATURES, catch22_feature_names

    names = catch22_feature_names()
    assert N_CATCH22_FEATURES == 22
    assert len(names) == N_CATCH22_FEATURES
    assert names[0] == "DN_HistogramMode_5"
    assert names[-1] == "FC_LocalSimple_mean3_stderr"
