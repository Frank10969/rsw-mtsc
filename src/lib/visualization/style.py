"""Style constants, colors and number formats of the result figures."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter
from matplotlib.typing import LineStyleType

COLUMN_WIDTH_IN = 3.4
DOUBLE_COLUMN_WIDTH_IN = 7.0

BASE_FONT_PT = 8
LABEL_PT = BASE_FONT_PT - 1.5

# Okabe-Ito palette (Okabe and Ito, 2008), distinguishable under the common color vision deficiencies
OKABE_ITO_ORANGE = "#E69F00"
OKABE_ITO_SKY_BLUE = "#56B4E9"
OKABE_ITO_GREEN = "#009E73"
OKABE_ITO_YELLOW = "#F0E442"
OKABE_ITO_BLUE = "#0072B2"
OKABE_ITO_VERMILLION = "#D55E00"
OKABE_ITO_PURPLE = "#CC79A7"
OKABE_ITO_BLACK = "#000000"

LEVEL_COLORS = {
    "D-HI": OKABE_ITO_ORANGE,
    "D-M": OKABE_ITO_GREEN,
    "D-LO": OKABE_ITO_BLUE,
}
LEVEL_MARKERS = {"D-HI": "o", "D-M": "s", "D-LO": "^"}
METRIC_LABELS = {
    "balanced_accuracy": "Balanced Accuracy",
    "f1_macro": "F1-Macro",
    "mcc": "MCC",
}

REFERENCE_COLOR = "#4d4d4d"
REFERENCE_LABELS = {
    "baseline_majority": "Baseline: most frequent class",
    "baseline_point": "Baseline: majority class per weld point",
}
REFERENCE_LINESTYLES: dict[str, LineStyleType] = {"baseline_majority": ":", "baseline_point": "--"}

# keys as in the axis-2 summary table
# orange, sky blue and purple have a contrast ratio below 3 to 1 on white
# so every architecture also carries its own marker
ARCHITECTURE_COLORS = {
    "minirocket": OKABE_ITO_GREEN,
    "quant": OKABE_ITO_ORANGE,
    "litemv": OKABE_ITO_SKY_BLUE,
    "fcnn": OKABE_ITO_PURPLE,
    "tabpfn_icl": OKABE_ITO_BLUE,
    "hybrid": OKABE_ITO_VERMILLION,
}
ARCHITECTURE_MARKERS = {
    "minirocket": "o",
    "quant": "s",
    "litemv": "^",
    "fcnn": "D",
    "tabpfn_icl": "v",
    "hybrid": "P",
}
ARCHITECTURE_NAMES = {
    "minirocket": "MINIROCKET",
    "quant": "QUANT",
    "litemv": "LITEMV",
    "fcnn": "FCNN",
    "tabpfn_icl": "TabPFN",
    "hybrid": "Hybrid-Ensemble",
}

# color range of shares and recalls
SHARE_VMIN = 0.0
SHARE_VMAX = 1.0
CENTER = 0.5  # horizontal center in axes or figure fraction

VALUE_LABEL_DECIMALS = 4
VALUE_LABEL_OFFSET_PT = 3
YLIM_PAD_FRACTION = 0.35  # room above the bars for the value labels, as a fraction of the data span
YLIM_HEADROOM_FACTOR = 2.4
DEGENERATE_SPAN_PAD = 0.01

# dict[Any, Any] because matplotlib 3.11 types rc_context keys as rcParams literals, 3.10 as str
RC_PARAMS: dict[Any, Any] = {
    "font.size": BASE_FONT_PT,
    "axes.titlesize": BASE_FONT_PT + 1,
    "axes.labelsize": BASE_FONT_PT,
    "xtick.labelsize": BASE_FONT_PT - 1,
    "ytick.labelsize": BASE_FONT_PT - 1,
    "legend.fontsize": BASE_FONT_PT - 1,
    "legend.frameon": False,
    "figure.titlesize": BASE_FONT_PT + 2,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}

# relative luminance after WCAG 2.2
# at 0.179 black and white text have equal contrast on the cell color
LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)
LUMINANCE_FLIP = 0.179
SRGB_KNEE = 0.03928
SRGB_SLOPE = 12.92
SRGB_OFFSET = 0.055
SRGB_GAMMA = 2.4

MINUS = "\N{MINUS SIGN}"


def format_number(value: float, decimals: int) -> str:
    """Return ``value`` with a fixed number of decimals."""
    return f"{value:.{decimals}f}"


def format_signed(value: float, decimals: int = VALUE_LABEL_DECIMALS) -> str:
    """Return ``value`` with an explicit sign and a typographic minus."""
    return f"{value:+.{decimals}f}".replace("-", MINUS)


def format_int(value: float) -> str:
    """Return ``value`` rounded to an integer with thousands separators."""
    return f"{round(value):,}"


def axis_formatter(decimals: int) -> FuncFormatter:
    """Return a tick formatter with fixed decimals and a typographic minus."""
    return FuncFormatter(lambda value, _pos: format_number(value, decimals).replace("-", MINUS))


def label_bars(
    ax: Axes,
    positions: list[float],
    values: list[float],
    decimals: int = VALUE_LABEL_DECIMALS,
    color: str | None = None,
) -> None:
    """Write each value above its bar.

    Parameters
    ----------
    ax : Axes
        Axes holding the bars.
    positions : list of float
        Bar centers on the x axis.
    values : list of float
        Bar heights, one per position.
    decimals : int, default=VALUE_LABEL_DECIMALS
        Decimals of the label.
    color : str, default=None
        Text color. None keeps the text color of the active style.
    """
    for position, value in zip(positions, values, strict=True):
        ax.annotate(
            format_number(value, decimals),
            (position, value),
            textcoords="offset points",
            xytext=(0, VALUE_LABEL_OFFSET_PT),
            ha="center",
            va="bottom",
            fontsize=LABEL_PT,
            color=color,
        )


def text_color(rgba: tuple[float, float, float, float]) -> str:
    """Return black or white, whichever has more contrast on ``rgba``."""

    def linear(channel: float) -> float:
        """Return the linear-light value of one sRGB channel."""
        if channel <= SRGB_KNEE:
            return channel / SRGB_SLOPE
        return float(((channel + SRGB_OFFSET) / (1.0 + SRGB_OFFSET)) ** SRGB_GAMMA)

    luminance = sum(weight * linear(channel) for weight, channel in zip(LUMINANCE_WEIGHTS, rgba[:3], strict=False))
    return "white" if luminance < LUMINANCE_FLIP else "black"


def tight_ylim(values: list[float], pad_fraction: float = YLIM_PAD_FRACTION) -> tuple[float, float]:
    """Return a narrow y range around ``values`` with headroom for value labels.

    Parameters
    ----------
    values : list of float
        Plotted values.
    pad_fraction : float, default=YLIM_PAD_FRACTION
        Padding below the minimum as a fraction of the span. The headroom above the maximum is
        ``YLIM_HEADROOM_FACTOR`` times this padding.

    Returns
    -------
    tuple of float
        Lower and upper y limit.
    """
    low, high = float(np.min(values)), float(np.max(values))
    span = high - low
    pad = span * pad_fraction if span > 0 else DEGENERATE_SPAN_PAD
    return low - pad, high + pad * YLIM_HEADROOM_FACTOR


@contextmanager
def context() -> Iterator[None]:
    """Apply the result-figure rcParams inside the block."""
    with plt.rc_context(RC_PARAMS):
        yield
