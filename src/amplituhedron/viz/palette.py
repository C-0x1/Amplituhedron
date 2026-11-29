"""The brand palette: colours, categorical series order, colormaps, plotting style and contrast checks."""

from __future__ import annotations

from typing import Any

from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import to_rgb as _to_rgb

from amplituhedron.core.errors import ValidationError

__all__ = [
    "ABYSS",
    "AZURE",
    "CATEGORICAL_DARK",
    "CATEGORICAL_LIGHT",
    "COBALT",
    "CYAN",
    "DIVERGING",
    "FOAM",
    "HAIRLINE",
    "INK",
    "MIDNIGHT",
    "MUTED",
    "PAPER",
    "SEQUENTIAL",
    "SKY",
    "TEXT",
    "ULTRAMARINE",
    "VERMILION",
    "apply_style",
    "contrast_ratio",
    "diverging_cmap",
    "plotly_template",
    "relative_luminance",
    "sequential_cmap",
    "series_color",
    "splash_cmap",
]

ABYSS = "#040B24"
MIDNIGHT = "#0A1430"
INK = "#0F2A6B"
ULTRAMARINE = "#1437C8"
COBALT = "#1F5BFF"
AZURE = "#4C8DFF"
SKY = "#79B4F5"
CYAN = "#22D3EE"
FOAM = "#EAF6FF"
PAPER = "#F7FAFF"
TEXT = "#0B1533"
MUTED = "#5B6B8C"
HAIRLINE = "#D5DEEE"
VERMILION = "#E8513A"

CATEGORICAL_LIGHT = ["#1F5BFF", "#E8513A", "#0E9FB0", "#B98600", "#7C5CFF", "#D6338A"]
CATEGORICAL_DARK = ["#4C8DFF", "#F2643F", "#1FAFC0", "#BC8E14", "#9080F5", "#E0559C"]
SEQUENTIAL = ["#79B4F5", "#4C8DFF", "#1F5BFF", "#1437C8", "#0F2A6B"]
DIVERGING = ["#E8513A", "#F4A898", "#D9DEE8", "#8FB0FF", "#1F5BFF"]
SPLASH = [MIDNIGHT, ULTRAMARINE, COBALT, CYAN, FOAM]


def relative_luminance(colour: str) -> float:
    """WCAG relative luminance of an sRGB colour given as ``"#rrggbb"``.

    Examples
    --------
    >>> relative_luminance("#FFFFFF")
    1.0
    """
    channels = _to_rgb(colour)
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(first: str, second: str) -> float:
    """WCAG contrast ratio between two colours, from 1 (identical) to 21 (black on white).

    Examples
    --------
    >>> round(contrast_ratio("#000000", "#FFFFFF"), 1)
    21.0
    """
    lighter, darker = sorted((relative_luminance(first), relative_luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def series_color(index: int, dark: bool = False) -> str:
    """The colour of categorical series ``index`` (0-based).  Series beyond the palette are refused.

    Raises
    ------
    ValidationError
        If ``index`` is outside the six categorical colours.

    Examples
    --------
    >>> series_color(0)
    '#1F5BFF'
    """
    palette = CATEGORICAL_DARK if dark else CATEGORICAL_LIGHT
    if not 0 <= index < len(palette):
        raise ValidationError(
            f"the palette has {len(palette)} categorical colours; series {index} would need a generated hue"
        )
    return palette[index]


def sequential_cmap() -> LinearSegmentedColormap:
    """Sequential colormap from sky to ink (lightness decreases monotonically)."""
    return LinearSegmentedColormap.from_list("amplituhedron_sequential", SEQUENTIAL)


def diverging_cmap() -> LinearSegmentedColormap:
    """Diverging colormap from vermilion through a neutral midpoint to cobalt."""
    return LinearSegmentedColormap.from_list("amplituhedron_diverging", DIVERGING)


def splash_cmap() -> LinearSegmentedColormap:
    """The brand gradient from midnight through ultramarine and cobalt to cyan and foam."""
    return LinearSegmentedColormap.from_list("amplituhedron_splash", SPLASH)


def apply_style(dark: bool = False) -> None:
    """Set matplotlib defaults: brand colours, recessive grid, thin lines and no top or right spines.

    Examples
    --------
    >>> apply_style()
    >>> rcParams["axes.spines.top"]
    False
    """
    surface = MIDNIGHT if dark else PAPER
    ink = FOAM if dark else TEXT
    rcParams.update(
        {
            "figure.facecolor": surface,
            "axes.facecolor": surface,
            "savefig.facecolor": surface,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": ink,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": ink,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": HAIRLINE,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.6,
            "lines.linewidth": 2.0,
            "axes.prop_cycle": _cycler(dark),
        }
    )


def _cycler(dark: bool) -> Any:
    from cycler import cycler

    return cycler(color=CATEGORICAL_DARK if dark else CATEGORICAL_LIGHT)


def plotly_template(dark: bool = False) -> dict[str, Any]:
    """A plotly layout dictionary in the brand colours (surface, text, grid and series order).

    Examples
    --------
    >>> plotly_template()["layout"]["paper_bgcolor"]
    '#F7FAFF'
    """
    surface = MIDNIGHT if dark else PAPER
    ink = FOAM if dark else TEXT
    return {
        "layout": {
            "paper_bgcolor": surface,
            "plot_bgcolor": surface,
            "font": {"color": ink, "family": "Helvetica, Arial, sans-serif"},
            "colorway": list(CATEGORICAL_DARK if dark else CATEGORICAL_LIGHT),
            "xaxis": {"gridcolor": HAIRLINE, "zerolinecolor": HAIRLINE},
            "yaxis": {"gridcolor": HAIRLINE, "zerolinecolor": HAIRLINE},
        }
    }
