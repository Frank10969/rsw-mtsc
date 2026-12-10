from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from axes.axis1_preprocessing.plots import result_figures
from lib.preprocessing import PRE_PHASE_LENGTH
from lib.xai.window_attribution import (
    METHODS,
    REGION_BOUNDARIES,
    UNIFORM_METHOD,
    WINDOW_WIDTH,
    phase_shares,
    summarize_phase_shares,
)

CLASS_NAMES = ["Burnt Spot", "Critical Error", "OK"]
N_WINDOWS = 32
N_CASES = 5
N_CHANNELS = 2
CASE_CLASSES = np.array([0, 1, 1, 0, 1])
WINDOWS = np.array([(start, start + WINDOW_WIDTH) for start in range(0, N_WINDOWS * WINDOW_WIDTH, WINDOW_WIDTH)])
PIPELINES = ("main_global_z", "pad_align")
SHARE_COLUMNS = list(REGION_BOUNDARIES)
NO_CLASS = "-"
EXPECTED_COLUMNS = ["pipeline", "method", "quality_class", "n", *SHARE_COLUMNS]


def attribution_record(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "windows": WINDOWS,
        "classes": CASE_CLASSES,
        "attribution": rng.normal(size=(N_CASES, N_CHANNELS, N_WINDOWS)),
    }


@pytest.fixture
def attributions() -> dict:
    return {
        pipeline_id: {method: attribution_record(10 * p + m) for m, method in enumerate(METHODS)}
        for p, pipeline_id in enumerate(PIPELINES)
    }


def test_rows_follow_pipeline_method_and_class_order_with_one_uniform_row_per_pipeline(attributions: dict) -> None:
    frame = summarize_phase_shares(attributions, CLASS_NAMES)

    expected_rows = []
    for pipeline_id in PIPELINES:
        expected_rows += [(pipeline_id, method, class_name) for method in METHODS for class_name in CLASS_NAMES[:2]]
        expected_rows.append((pipeline_id, UNIFORM_METHOD, NO_CLASS))
    assert list(frame.columns) == EXPECTED_COLUMNS
    observed = list(zip(frame["pipeline"], frame["method"], frame["quality_class"].fillna(NO_CLASS), strict=True))
    assert observed == expected_rows
    assert frame["n"].dtype == pd.Int64Dtype()
    assert list(frame["n"][:2]) == [2, 3]
    assert frame.loc[frame["method"] == UNIFORM_METHOD, "n"].isna().all()


def test_shares_use_the_main_offset_for_main_pipelines_and_none_otherwise(attributions: dict) -> None:
    frame = summarize_phase_shares(attributions, CLASS_NAMES)

    for pipeline_id, offset in (("main_global_z", PRE_PHASE_LENGTH), ("pad_align", 0)):
        record = attributions[pipeline_id]["lime"]
        in_scope = (frame["pipeline"] == pipeline_id) & (frame["method"] == "lime")
        row = frame[in_scope & (frame["quality_class"] == "Critical Error")]
        windows = [tuple(pair) for pair in WINDOWS.tolist()]
        expected = phase_shares(record["attribution"][CASE_CLASSES == 1], windows, offset)
        assert row[SHARE_COLUMNS].iloc[0].to_dict() == expected


def test_uniform_row_spreads_one_unit_over_the_windows_of_the_first_method(attributions: dict) -> None:
    frame = summarize_phase_shares(attributions, CLASS_NAMES, time_offsets={"main_global_z": 0, "pad_align": 50})

    uniform = frame[frame["method"] == UNIFORM_METHOD].set_index("pipeline")
    windows = [tuple(pair) for pair in WINDOWS.tolist()]
    for pipeline_id, offset in (("main_global_z", 0), ("pad_align", 50)):
        expected = phase_shares(np.ones((1, 1, N_WINDOWS)), windows, offset)
        assert uniform.loc[pipeline_id, SHARE_COLUMNS].to_dict() == expected


def test_given_time_offsets_replace_the_default_offsets(attributions: dict) -> None:
    default = summarize_phase_shares(attributions, CLASS_NAMES)
    shifted = summarize_phase_shares(attributions, CLASS_NAMES, time_offsets={"main_global_z": 0, "pad_align": 0})

    pad_rows = default["pipeline"] == "pad_align"
    pd.testing.assert_frame_equal(default[pad_rows], shifted[pad_rows])
    assert not default[~pad_rows][SHARE_COLUMNS].equals(shifted[~pad_rows][SHARE_COLUMNS])


def test_a_pipeline_without_methods_stops_the_iteration() -> None:
    with pytest.raises(StopIteration):
        summarize_phase_shares({"pad_align": {}}, CLASS_NAMES)


def test_figure_methods_are_the_attribution_methods() -> None:
    assert result_figures.ATTRIBUTION_METHODS == METHODS == ("lime", "occlusion")
