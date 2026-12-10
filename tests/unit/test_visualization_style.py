from __future__ import annotations

import pytest
from matplotlib import colormaps

from lib.visualization.style import text_color

STEPS = 10
EXPECTED_TEXT_COLORS = {
    "viridis": ["white"] * 5 + ["black"] * 6,
    "magma": ["white"] * 6 + ["black"] * 5,
    "Blues": ["black"] * 8 + ["white"] * 3,
}


@pytest.mark.parametrize(
    ("rgba", "expected"),
    [
        ((1.0, 1.0, 1.0, 1.0), "black"),
        ((0.0, 0.0, 0.0, 1.0), "white"),
        ((0.5, 0.5, 0.5, 1.0), "black"),
        ((0.2, 0.2, 0.2, 0.1), "white"),
        ((0.03, 0.03, 0.03, 1.0), "white"),
        ((0.0, 0.0, 1.0, 1.0), "white"),
        ((1.0, 1.0, 0.0, 1.0), "black"),
    ],
)
def test_text_color_picks_the_color_with_more_contrast_and_ignores_alpha(
    rgba: tuple[float, float, float, float], expected: str
) -> None:
    assert text_color(rgba) == expected


@pytest.mark.parametrize("name", sorted(EXPECTED_TEXT_COLORS))
def test_text_color_along_a_colormap_flips_once_at_the_luminance_threshold(name: str) -> None:
    colormap = colormaps[name]

    observed = [text_color(colormap(step / STEPS)) for step in range(STEPS + 1)]

    assert observed == EXPECTED_TEXT_COLORS[name]
