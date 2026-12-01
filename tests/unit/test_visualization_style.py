import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from lib.visualization import layout, paired_scaling, style
from lib.visualization.confusion import confusion_cell_text, confusion_row_shares, draw_confusion_panel

COUNTS = np.array([[1000.0, 7000.0], [0.0, 0.0]])
CLASS_NAMES = ["class_A", "class_B"]
N_PANELS = 3


def test_number_formats_use_decimal_point() -> None:
    assert style.format_number(0.125, 2) == "0.12"
    assert style.format_signed(0.0973) == "+0.0973"
    assert style.format_signed(-0.05, 2) == f"{style.MINUS}0.05"
    assert style.format_int(1_000_000) == "1,000,000"
    assert style.axis_formatter(1)(-0.25, None) == f"{style.MINUS}0.2"


def test_tight_ylim_pads_span_and_degenerate_values() -> None:
    low, high = style.tight_ylim([0.5, 0.6])
    assert low == pytest.approx(0.5 - 0.035)
    assert high == pytest.approx(0.6 + 0.035 * style.YLIM_HEADROOM_FACTOR)
    assert style.tight_ylim([0.5, 0.5])[0] == pytest.approx(0.5 - style.DEGENERATE_SPAN_PAD)


def test_text_color_flips_on_luminance() -> None:
    assert style.text_color((0.0, 0.0, 0.0, 1.0)) == "white"
    assert style.text_color((1.0, 1.0, 1.0, 1.0)) == "black"


def test_confusion_shares_and_cell_text() -> None:
    shares = confusion_row_shares(COUNTS)
    assert shares[1].tolist() == [0.0, 0.0]
    assert confusion_cell_text(COUNTS, shares)[0][0] == "12.5 %\n1,000"


def test_panels_render_and_save_png(tmp_path) -> None:
    with style.context():
        fig, axes = plt.subplots(1, N_PANELS, figsize=(style.DOUBLE_COLUMN_WIDTH_IN, layout.row_height(2)))
        layout.panel_letters(axes)
        style.label_bars(axes[0], [0.0, 1.0], [0.4, 0.5], decimals=2)
        shares = confusion_row_shares(COUNTS)
        draw_confusion_panel(axes[1], shares, confusion_cell_text(COUNTS, shares), CLASS_NAMES, 0.0, 1.0, "")
        values = np.array([[0.2, 0.9], [np.nan, np.nan]])
        image = layout.heatmap_panel(
            axes[2],
            values,
            [["0.20", "0.90"], ["", ""]],
            ["r0", "r1"],
            CLASS_NAMES,
            {1: "OOM"},
            [["(0.10)", ""], ["", ""]],
        )
        layout.shared_colorbar(fig, image, [axes[2]], "Recall")
        handles = [layout.reference_handle(key) for key in style.REFERENCE_LABELS]
        layout.bottom_legend(fig, [*handles, layout.note_handle("* note")], ncol=3)
        layout.footnote_below(fig, axes, [layout.note_handle("footnote")])
        assert plt.rcParams["font.size"] == style.BASE_FONT_PT
    assert [ax.texts[0].get_text() for ax in axes] == ["(a)", "(b)", "(c)"]
    assert "0.40" in [text.get_text() for text in axes[0].texts]
    assert axes[1].get_xlabel() == "Predicted label"
    path = layout.save(fig, tmp_path, "figure")
    assert path.suffix == ".png"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not plt.fignum_exists(fig.number)


def test_reference_handle_label_override() -> None:
    assert layout.reference_handle("baseline_point").get_label() == style.REFERENCE_LABELS["baseline_point"]
    assert layout.reference_handle("baseline_point", "custom").get_linestyle() == "--"


def test_paired_scaling_uses_explicit_figure_note_without_global_state() -> None:
    assert not hasattr(paired_scaling, "FIGURE_NOTE")
    assert not hasattr(paired_scaling, "set_figure_note")

    fig_noted, _ = plt.subplots()
    paired_scaling.save_and_keep_open(fig_noted, save_path=None, figure_note="probe note")
    assert "probe note" in [text.get_text() for text in fig_noted.texts]
    plt.close(fig_noted)

    fig_plain, _ = plt.subplots()
    paired_scaling.save_and_keep_open(fig_plain, save_path=None)
    assert "probe note" not in [text.get_text() for text in fig_plain.texts]
    plt.close(fig_plain)
