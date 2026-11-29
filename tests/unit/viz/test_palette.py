import matplotlib.pyplot as plt
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.palette import (
    CATEGORICAL_DARK,
    CATEGORICAL_LIGHT,
    MIDNIGHT,
    PAPER,
    apply_style,
    contrast_ratio,
    diverging_cmap,
    plotly_template,
    relative_luminance,
    sequential_cmap,
    series_color,
    splash_cmap,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_every_categorical_colour_has_enough_contrast():
    for colour in CATEGORICAL_LIGHT:
        assert contrast_ratio(colour, PAPER) >= 3
    for colour in CATEGORICAL_DARK:
        assert contrast_ratio(colour, MIDNIGHT) >= 3


def test_series_beyond_the_palette_are_refused():
    assert series_color(0) == CATEGORICAL_LIGHT[0]
    assert series_color(0, dark=True) == CATEGORICAL_DARK[0]
    with pytest.raises(ValidationError):
        series_color(6)
    with pytest.raises(ValidationError):
        series_color(-1)


def _lightness_sequence(cmap, samples=5):
    values = [cmap(i / (samples - 1))[:3] for i in range(samples)]
    return [relative_luminance("#" + "".join(f"{round(255 * c):02X}" for c in rgb)) for rgb in values]


def _is_monotone(seq):
    increasing = all(b >= a for a, b in zip(seq, seq[1:], strict=False))
    decreasing = all(b <= a for a, b in zip(seq, seq[1:], strict=False))
    return increasing or decreasing


def test_colormaps_are_monotone_in_lightness():
    assert _is_monotone(_lightness_sequence(sequential_cmap()))
    assert _is_monotone(_lightness_sequence(splash_cmap()))
    diverging = diverging_cmap()
    assert diverging(0.0) != diverging(1.0)


def test_contrast_and_luminance_basics():
    assert contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert contrast_ratio("#777777", "#777777") == pytest.approx(1.0)
    assert relative_luminance("#FFFFFF") == pytest.approx(1.0)


def test_style_and_template_use_the_brand_colours():
    apply_style(dark=False)
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["figure.facecolor"] == PAPER
    apply_style(dark=True)
    assert plt.rcParams["figure.facecolor"] == MIDNIGHT
    apply_style(dark=False)
    template = plotly_template(dark=True)
    assert template["layout"]["paper_bgcolor"] == MIDNIGHT
    assert template["layout"]["colorway"] == CATEGORICAL_DARK
