"""Bar chart of the axis 1 factorial main effects and interactions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lib.logging_setup import get_logger
from lib.visualization.common import finish_plot

logger = get_logger(__name__)

EFFECTS_FILE = "factorial_effects.json"
DEFAULT_FIGURE_NAME = "main_effects.png"

FIGURE_SIZE = (9.0, 5.5)
BAR_HEIGHT = 0.62
GROUP_GAP = 0.7
ERROR_CAPSIZE = 4
ZERO_LINE_WIDTH = 1.0
VALUE_LABEL_OFFSET = 0.0007
VALUE_LABEL_SIZE = 9
SEPARATOR_ALPHA = 0.35
X_MARGIN = 0.006

COLOR_OUTSIDE = "steelblue"
COLOR_INSIDE = "#b0b0b0"

NORM_LABELS = {
    "global_z": "global (P2)",
    "instance_z": "per instance (P3)",
    "point_z": "per point (P4)",
}
NORM_ORDER = ("global_z", "instance_z", "point_z")

TRIM_LABEL = "MAIN window instead of full"
AXIS_LABEL = "Effect on test F1-macro"
GROUP_MAIN = "Main effects"
GROUP_INTERACTION = "Interactions"
LEGEND_OUTSIDE = "Magnitude above the noise band"
LEGEND_INSIDE = "Magnitude within the noise band"


def collect_effects(effects: dict) -> list[tuple[str, float, float, str]]:
    """Return (label, effect, noise, group) rows in plot order, bottom row first."""
    rows: list[tuple[str, float, float, str]] = []
    for key in reversed(NORM_ORDER):
        entry = effects["trim_x_norm_interactions"][key]
        rows.append((f"MAIN \u00d7 {NORM_LABELS[key]}", entry["effect"], entry["noise"], GROUP_INTERACTION))
    for key in reversed(NORM_ORDER):
        entry = effects["norm_main_effects"][key]
        rows.append((f"Normalization {NORM_LABELS[key]}", entry["effect"], entry["noise"], GROUP_MAIN))
    trim = effects["trim_main_effect"]
    rows.append((TRIM_LABEL, trim["effect"], trim["noise"], GROUP_MAIN))
    return rows


def plot_factorial_effects(effects: dict, save_path: Path) -> None:
    """Plot effects as horizontal bars with the seed noise as error bars.

    Bars whose magnitude exceeds their noise get the highlight color.

    Parameters
    ----------
    effects : dict
        Output of ``compute_factorial_effects``.
    save_path : Path
        Target image file.
    """
    rows = collect_effects(effects)
    n_interactions = sum(1 for row in rows if row[3] == GROUP_INTERACTION)
    positions = np.array([i + (GROUP_GAP if i >= n_interactions else 0.0) for i in range(len(rows))])

    values = np.array([row[1] for row in rows])
    noises = np.array([row[2] for row in rows])
    colors = [COLOR_OUTSIDE if abs(v) > n else COLOR_INSIDE for v, n in zip(values, noises)]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.barh(positions, values, height=BAR_HEIGHT, color=colors, xerr=noises, capsize=ERROR_CAPSIZE, ecolor="black")
    ax.axvline(0.0, color="black", linewidth=ZERO_LINE_WIDTH)
    ax.set_yticks(positions)
    ax.set_yticklabels([row[0] for row in rows])
    ax.set_xlabel(AXIS_LABEL)

    for position, value, noise in zip(positions, values, noises):
        offset = VALUE_LABEL_OFFSET if value >= 0 else -VALUE_LABEL_OFFSET
        alignment = "left" if value >= 0 else "right"
        text = f"{value:+.4f}"
        # Place the label beyond the end of the error bar.
        ax.text(
            value + noise * np.sign(value) + offset,
            position,
            text,
            va="center",
            ha=alignment,
            fontsize=VALUE_LABEL_SIZE,
        )

    separator = (positions[n_interactions - 1] + positions[n_interactions]) / 2
    ax.axhline(separator, color="black", linewidth=ZERO_LINE_WIDTH, alpha=SEPARATOR_ALPHA)

    span = max(abs(values) + noises) + X_MARGIN
    ax.set_xlim(-span, span)
    ax.text(-span, positions[-1] + BAR_HEIGHT, GROUP_MAIN, fontweight="bold", va="bottom")
    ax.text(-span, positions[n_interactions - 1] + BAR_HEIGHT, GROUP_INTERACTION, fontweight="bold", va="bottom")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_OUTSIDE), plt.Rectangle((0, 0), 1, 1, color=COLOR_INSIDE)]
    ax.legend(handles, [LEGEND_OUTSIDE, LEGEND_INSIDE], loc="lower right", framealpha=0.9)

    finish_plot(fig, str(save_path))
    logger.info("Wrote factorial-effects figure to %s", save_path)


def main() -> None:
    """Plot the factorial effects of a run from the command line."""
    parser = argparse.ArgumentParser(description="Main-effect plot of the axis 1 factorial design.")
    parser.add_argument("run_dir", type=Path, help="Axis 1 run directory holding factorial_effects.json")
    parser.add_argument("--out", type=Path, default=None, help="target PNG path (default: <run_dir>/main_effects.png)")
    args = parser.parse_args()

    effects = json.loads((args.run_dir / EFFECTS_FILE).read_text(encoding="utf-8"))
    save_path = args.out if args.out is not None else args.run_dir / DEFAULT_FIGURE_NAME
    plot_factorial_effects(effects, save_path)


if __name__ == "__main__":
    main()
