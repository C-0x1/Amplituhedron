"""Gallery figures: README visuals (a light hero, key numbers, a divider, two mosaics, the palettes)."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from amplituhedron.viz import palette
from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _overview_data as overview
from amplituhedron.viz.gallery import _thumbnails as thumbs
from amplituhedron.viz.palette import COBALT, HAIRLINE, INK, MUTED, PAPER, TEXT, splash_cmap

__all__ = ["divider", "engines_grid", "hero_light", "notebook_mosaic", "palette_strip", "stats_strip"]

STRIP = (16.0, 2.6)
RULE = (16.0, 0.9)
ENGINES: tuple[tuple[str, str, thumbs.Thumbnail], ...] = (
    ("Positive Grassmannian", "20 minors of a positive 3 × 6 matrix", thumbs.minors),
    ("Positroids", "the 33 cells of Gr(2, 4)", thumbs.hasse),
    ("Amplituhedron", "600 points of A(6, 2, 2) by kermit cell", thumbs.kermit),
    ("Canonical forms", "the form of a pentagon", thumbs.form),
    ("Amplitudes", "hexagon cross-ratios", thumbs.cross_ratios),
    ("Integrals", "the box function", thumbs.box),
    ("Cluster algebras", "the associahedron of Gr(2, 6)", thumbs.associahedron),
    ("Numerics", "error against precision", thumbs.precision),
)
NOTEBOOKS: tuple[tuple[int, str, thumbs.Thumbnail], ...] = (
    (2, "Grassmannian construction", thumbs.matrix),
    (3, "Positivity verification", thumbs.minors),
    (5, "Amplituhedron mapping", thumbs.cloud),
    (6, "Boundary exploration", thumbs.degeneration),
    (7, "Triangulation cells", thumbs.kermit),
    (8, "Canonical forms", thumbs.form),
    (9, "Scattering amplitudes", thumbs.amplitudes),
    (10, "Numerical validation", thumbs.precision),
    (13, "Advanced positive geometry", thumbs.adjoint),
    (15, "Momentum twistors", thumbs.cross_ratios),
    (16, "Symbolic integration", thumbs.box),
    (17, "Cluster algebras", thumbs.associahedron),
)
SHADOW = "the amplituhedron tiles show four chart coordinates projected to two"


@figure(
    "hero_light",
    "Amplituhedron on a light surface",
    "The hero banner on the light surface: images Y = C Z of 1500 sampled totally positive matrices for "
    "n = 7, k = 2, m = 2, projected from four chart coordinates to two, beside the name of the project.",
    "The wordmark Amplituhedron in dark blue on a pale background, beside a cloud of blue points.",
)
def hero_light() -> Figure:
    """Light-surface variant of the hero banner."""
    fig = cv.canvas()
    back = fig.add_axes((0, 0, 1, 1))
    x, y = np.meshgrid(np.linspace(0, 1, 320), np.linspace(0, 1, 180))
    glow = np.exp(-(((x - 0.74) / 0.3) ** 2 + ((y - 0.46) / 0.45) ** 2))
    wash = LinearSegmentedColormap.from_list("amplituhedron_wash", [PAPER, "#D6E6FF"])
    back.imshow(glow, cmap=wash, vmin=0, vmax=1, aspect="auto", origin="lower", interpolation="bicubic")
    back.axis("off")
    points = overview.hero_cloud()
    height = (points[:, 1] - points[:, 1].min()) / np.ptp(points[:, 1])
    ax = cv.panel(fig, (5.7, 0.95, 5.8, 5.0))
    ax.patch.set_alpha(0)
    ax.scatter(points[:, 0], points[:, 1], s=80, color=COBALT, alpha=0.035, linewidths=0)
    ax.scatter(points[:, 0], points[:, 1], s=5.5, color=splash_cmap()(0.62 - 0.42 * height), linewidths=0)
    ax.axis("off")
    fig.text(cv.LEFT, 0.665, "Amplituhedron", fontsize=50, fontweight="bold", color=INK, va="center")
    fig.text(cv.LEFT, 0.53, "A laboratory for positive geometry", fontsize=19, color=TEXT, va="center")
    topics = "positive Grassmannians · positroids · canonical forms · amplitudes"
    fig.text(cv.LEFT, 0.42, topics, fontsize=11.5, color=MUTED, va="center")
    promise = "exact arithmetic, and a status label on every result"
    fig.text(cv.LEFT, 0.355, promise, fontsize=11.5, color=MUTED, va="center")
    cv.projection_note(
        fig, "principal components of 1500 sampled points of A(n=7, k=2, m=2), four chart coordinates to two"
    )
    return fig


@figure(
    "stats_strip",
    "Key numbers of the project",
    "Five numbers counted from the repository when the figure was rendered: public modules, test "
    "functions, catalogue features implemented, research notebooks and gallery figures.",
    "A wide strip with five large numbers, each above a short label.",
)
def stats_strip() -> Figure:
    """A wide strip of key numbers computed from the repository at render time."""
    fig = cv.canvas(STRIP)
    counts = overview.repository_counts()
    total = counts["features in the catalogue"]
    tiles = (
        (counts["modules"], "public modules"),
        (counts["test functions"], "test functions"),
        (counts["features"], f"of {total} catalogue features"),
        (counts["notebooks"], "research notebooks"),
        (counts["figures"], "gallery figures"),
    )
    ax = cv.inches(fig)
    width = STRIP[0] / len(tiles)
    for index, (value, name) in enumerate(tiles):
        centre = (index + 0.5) * width
        shown = "—" if value is None else f"{value:,}".replace(",", " ")
        cv.label(ax, centre, 1.6, shown, size=40, weight="bold", colour=INK, ha="center")
        cv.label(ax, centre, 0.78, name, size=13, colour=MUTED, ha="center")
        if index:
            ax.plot([index * width] * 2, [0.65, 2.0], color=HAIRLINE, linewidth=1.0)
    fig.text(0.012, 0.06, "counted from the repository at render time", fontsize=8, color=MUTED, va="bottom")
    return fig


@figure(
    "divider",
    "A section divider",
    "A thin wave in the colours of the brand gradient on a transparent background, used between the "
    "sections of the README.",
    "A thin horizontal wave that runs from dark blue through bright blue to cyan.",
)
def divider() -> Figure:
    """A thin wave of the splash gradient used as a section separator."""
    fig = cv.canvas(RULE)
    fig.patch.set_facecolor((0.0, 0.0, 0.0, 0.0))
    ax = fig.add_axes((0.02, 0.0, 0.96, 1.0))
    ax.patch.set_alpha(0)
    xs = np.linspace(0.0, 1.0, 700)
    for layer, (shift, width, alpha) in enumerate(((0.0, 2.6, 1.0), (0.9, 1.6, 0.55), (1.9, 1.1, 0.35))):
        ys = 0.26 * np.sin(2 * np.pi * (2.0 + 0.35 * layer) * xs + shift) * np.sin(np.pi * xs) ** 0.6
        points = np.column_stack([xs, ys])
        for start in range(0, len(xs) - 1, 4):
            piece = points[start : start + 5]
            colour = splash_cmap()(0.18 + 0.66 * float(piece[0, 0]))
            ax.plot(
                piece[:, 0], piece[:, 1], color=colour, linewidth=width, alpha=alpha, solid_capstyle="round"
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    return fig


@figure(
    "engines_grid",
    "Eight engines, one plot each",
    "Eight small plots, one for each mathematical engine of the library and drawn from that engine's "
    "own results: minors, a closure poset, sampled points of an amplituhedron, a canonical form, "
    "cross-ratios, the box function, an exchange graph and a precision sweep.",
    "A grid of two rows and four columns of small plots, each with a name and a short description below.",
)
def engines_grid() -> Figure:
    """A 2 x 4 grid of small plots, one per engine, each drawn by that engine."""
    fig = cv.canvas()
    cv.heading(
        fig,
        f"{len(ENGINES)} engines, each drawing its own result",
        "Every tile is computed by the engine it names when the figure is rendered.",
    )
    text = cv.inches(fig)
    for index, (name, detail, draw) in enumerate(ENGINES):
        left = 0.55 + (index % 4) * 2.78
        bottom = 3.7 if index < 4 else 1.35
        ax = cv.panel(fig, (left, bottom, 2.5, 1.55))
        draw(ax)
        thumbs.bare(ax)
        cv.label(text, left, bottom - 0.2, name, size=10.5, weight="bold")
        cv.label(text, left, bottom - 0.43, detail, size=8.5, colour=MUTED)
    cv.projection_note(fig, SHADOW)
    return fig


@figure(
    "notebook_mosaic",
    "A mosaic of the research notebooks",
    "Twelve small plots on the topics of twelve of the research notebooks, each computed by the library "
    "calls that the notebook uses. The number in the corner of a tile is the number of its notebook.",
    "A mosaic of three rows and four columns of small plots, each with a two-digit number in its corner.",
)
def notebook_mosaic() -> Figure:
    """A 3 x 4 mosaic of plots produced by the research notebooks' topics."""
    fig = cv.canvas()
    available = overview.repository_counts()["notebooks"]
    whole = f"the {available} research notebooks" if available else "the research notebooks"
    cv.heading(
        fig,
        f"{len(NOTEBOOKS)} of {whole}, one plot each",
        "The label is the number of the notebook; the plot is recomputed here from the same library calls.",
    )
    text = cv.inches(fig)
    for index, (number, topic, draw) in enumerate(NOTEBOOKS):
        left = 0.55 + (index % 4) * 2.78
        bottom = 4.3 - (index // 4) * 1.55
        ax = cv.panel(fig, (left, bottom, 2.5, 1.1))
        draw(ax)
        thumbs.bare(ax)
        cv.label(text, left, bottom - 0.17, f"{number:02d}", size=9.5, weight="bold")
        cv.label(text, left + 0.32, bottom - 0.17, topic, size=8.5, colour=MUTED)
    cv.projection_note(fig, SHADOW)
    return fig


def _swatches(
    fig: Figure, corner: tuple[float, float], name: str, colours: list[tuple[str, str]], surface: str = PAPER
) -> None:
    """A titled row of swatches from ``corner`` (left, top), each with a label and its code below it."""
    ax = cv.inches(fig)
    left, top = corner
    width = 0.8
    cv.label(ax, left, top + 0.22, name, size=10.5, weight="bold")
    band = Rectangle((left - 0.08, top - 0.7), len(colours) * (width + 0.1) + 0.06, 0.78, color=surface)
    ax.add_patch(band)
    for index, (label, colour) in enumerate(colours):
        x = left + index * (width + 0.1)
        ax.add_patch(
            Rectangle((x, top - 0.62), width, 0.62, facecolor=colour, edgecolor=HAIRLINE, linewidth=0.6)
        )
        cv.label(ax, x, top - 0.86, label, size=7.5)
        cv.label(ax, x, top - 1.04, colour.upper(), size=7, colour=MUTED, family="monospace")


@figure(
    "palette_strip",
    "The brand palette and the chart palettes",
    "The eleven named colours of the brand palette and the palettes used in charts: six categorical "
    "colours for light and for dark surfaces, a sequential ramp of one hue and a diverging ramp with a "
    "neutral midpoint.",
    "Three rows of labelled colour swatches with their hexadecimal codes.",
)
def palette_strip() -> Figure:
    """The brand palette and the two chart palettes as labelled swatches."""
    fig = cv.canvas()
    brand = (
        "ABYSS",
        "MIDNIGHT",
        "INK",
        "ULTRAMARINE",
        "COBALT",
        "AZURE",
        "SKY",
        "CYAN",
        "FOAM",
        "PAPER",
        "VERMILION",
    )
    cv.heading(
        fig,
        f"{len(brand)} brand colours and four chart palettes, each with one job",
        "Categorical colours name things, the sequential ramp shows size, the diverging ramp shows sign.",
    )
    _swatches(fig, (0.6, 5.15), "Brand", [(name.capitalize(), getattr(palette, name)) for name in brand])
    light = [(f"series {index + 1}", colour) for index, colour in enumerate(palette.CATEGORICAL_LIGHT)]
    dark = [(f"series {index + 1}", colour) for index, colour in enumerate(palette.CATEGORICAL_DARK)]
    _swatches(fig, (0.6, 3.6), "Categorical, light surface, in this fixed order", light)
    _swatches(fig, (6.3, 3.6), "Categorical, dark surface", dark, surface=palette.MIDNIGHT)
    ramp = [(f"step {index + 1}", colour) for index, colour in enumerate(palette.SEQUENTIAL)]
    signs = [
        (name, colour)
        for name, colour in zip(("negative", "", "zero", "", "positive"), palette.DIVERGING, strict=True)
    ]
    _swatches(fig, (0.6, 2.05), "Sequential: one hue, light to dark", ramp)
    _swatches(fig, (6.3, 2.05), "Diverging: two hues around a neutral grey", signs)
    cv.note(
        fig,
        f"Text is set in {TEXT} or {MUTED} on the surface {PAPER}, never in a series colour. The dark "
        "surface has its own categorical steps, chosen for it and not derived by inversion.",
    )
    return fig
