"""Private layout helpers shared by the gallery modules: canvases, headings, cards and notes."""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from amplituhedron.viz._common import PROJECTION_NOTE
from amplituhedron.viz.figures import CANVAS_GID
from amplituhedron.viz.palette import FOAM, HAIRLINE, MIDNIGHT, MUTED, PAPER, SKY, TEXT, apply_style

__all__: list[str] = []

WIDE = (12.0, 6.75)
SQUARE = (7.0, 7.0)
CARD = "#FFFFFF"
LEFT = 0.045  # left margin of headings and notes, as a fraction of the figure width


def canvas(size: tuple[float, float] = WIDE, dark: bool = False) -> Figure:
    """A branded figure that is saved at exactly the size of its canvas."""
    apply_style(dark=dark)
    fig = plt.figure(figsize=size)
    fig.patch.set_facecolor(MIDNIGHT if dark else PAPER)
    fig.set_gid(CANVAS_GID)  # saved at exactly this size, see ``save_figure``
    return fig


def heading(fig: Figure, title: str, subtitle: str = "", dark: bool = False) -> None:
    """The takeaway as the title, with an optional muted line under it."""
    height = fig.get_size_inches()[1]
    fig.text(
        LEFT, 1 - 0.42 / height, title, fontsize=17, fontweight="bold", color=FOAM if dark else TEXT, va="top"
    )
    if subtitle:
        fig.text(LEFT, 1 - 0.82 / height, subtitle, fontsize=10.5, color=SKY if dark else MUTED, va="top")


def note(fig: Figure, text: str, dark: bool = False) -> None:
    """A small note in the bottom-left corner, wrapped to the width of the canvas."""
    width, height = fig.get_size_inches()
    wrapped = textwrap.fill(text, width=int(width * 15.5))
    fig.text(
        LEFT,
        0.22 / height,
        wrapped,
        fontsize=8.5,
        color=SKY if dark else MUTED,
        va="bottom",
        linespacing=1.35,
    )


def projection_note(fig: Figure, chart: str, dark: bool = False) -> None:
    """The projection disclaimer of the library, followed by the description of the chart."""
    note(fig, f"{PROJECTION_NOTE} Chart: {chart}.", dark=dark)


def inches(fig: Figure) -> Axes:
    """Invisible axes over the whole figure whose data units are inches, for diagrams."""
    width, height = fig.get_size_inches()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return ax


def panel(fig: Figure, rect: tuple[float, float, float, float], **kwargs: Any) -> Axes:
    """Plot axes at ``rect`` (left, bottom, width, height in inches)."""
    width, height = fig.get_size_inches()
    left, bottom, w, h = rect
    ax = fig.add_axes((left / width, bottom / height, w / width, h / height), **kwargs)
    ax.set_facecolor(fig.get_facecolor())
    ax.set_axisbelow(True)
    return ax


def card(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    face: str = CARD,
    edge: str = HAIRLINE,
    radius: float = 0.08,
) -> FancyBboxPatch:
    """A rounded rectangle with its lower-left corner at ``(x, y)``, in the units of ``ax``."""
    patch = FancyBboxPatch(
        (x + radius, y + radius),
        w - 2 * radius,
        h - 2 * radius,
        boxstyle=f"round,pad={radius},rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.8,
    )
    ax.add_patch(patch)
    return patch


def bar(ax: Axes, x: float, y: float, w: float, h: float, colour: str) -> None:
    """A thin filled bar with rounded ends, used for meters and progress tracks."""
    if w <= 0:
        return
    radius = min(h, w) / 2
    card(ax, x, y, w, h, face=colour, edge="none", radius=radius)


def column(
    fig: Figure, x: float, top: float, lines: tuple[tuple[str, str, str], ...], step: float = 0.34
) -> None:
    """A column of short lines (text, colour, weight) from ``(x, top)`` downwards, in inches.

    Lines in the muted colour are running text and are set closer together than list entries.
    """
    ax = inches(fig)
    y = top
    for line, colour, weight in lines:
        ax.text(x, y, line, fontsize=10.5, color=colour, fontweight=weight, va="center")
        y -= step * (0.76 if colour == MUTED else 1.0)


def spread(anchors: Sequence[Any], width: float = 0.3, height: float = 0.13) -> list[tuple[float, float]]:
    """Move label anchors apart vertically until no two label boxes of the given size overlap."""
    points = [[float(a[0]), float(a[1])] for a in anchors]
    for _ in range(60):
        for i, p in enumerate(points):
            for q in points[i + 1 :]:
                if abs(p[0] - q[0]) < width and abs(p[1] - q[1]) < height:
                    push = (height - abs(p[1] - q[1])) / 2 + 1e-3
                    direction = 1.0 if p[1] >= q[1] else -1.0
                    p[1] += direction * push
                    q[1] -= direction * push
    return [(p[0], p[1]) for p in points]


def vertical_marks(
    ax: Axes, marks: Sequence[tuple[float, str]], stagger: float = 0.0, font: float = 9.0
) -> None:
    """Dashed vertical lines at the given positions, each named just above the frame.

    With ``stagger`` every second name is raised by that fraction of the height of the axes.
    """
    for slot, (x, text) in enumerate(sorted(marks)):
        ax.axvline(x, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
        ax.text(
            x,
            1.015 + stagger * (slot % 2),
            text,
            transform=ax.get_xaxis_transform(),
            fontsize=font,
            color=TEXT,
            ha="center",
            va="bottom",
        )


def legend_row(ax: Axes, columns: int, height: float = 1.07) -> None:
    """A frameless legend in one row above the axes, with its text in the text colour."""
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, height),
        ncol=columns,
        frameon=False,
        fontsize=9.5,
        labelcolor=TEXT,
        handlelength=1.4,
        columnspacing=1.4,
    )


def label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    size: float = 10.0,
    weight: str = "normal",
    colour: str = TEXT,
    ha: str = "left",
    **kwargs: Any,
) -> None:
    """One line of text in a diagram, vertically centred on ``y``."""
    ax.text(x, y, text, fontsize=size, fontweight=weight, color=colour, ha=ha, va="center", **kwargs)


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], bend: float = 0.0) -> None:
    """A thin arrow between two points of a diagram, optionally curved."""
    style = f"arc3,rad={bend}"
    patch = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=12, color=MUTED, linewidth=1.2, connectionstyle=style
    )
    ax.add_patch(patch)


def titled_card(
    ax: Axes, rect: tuple[float, float, float, float], title: str, body: str = "", accent: str = SKY
) -> None:
    """A card at ``rect`` with a coloured bar on its left, a bold title and a muted second line."""
    x, y, w, h = rect
    card(ax, x, y, w, h)
    bar(ax, x + 0.1, y + 0.12, 0.07, h - 0.24, accent)
    label(ax, x + 0.3, y + h / 2 + (0.13 if body else 0.0), title, size=10.5, weight="bold")
    if body:
        label(ax, x + 0.3, y + h / 2 - 0.15, body, size=8.5, colour=MUTED)


def wrap(text: str, width: int) -> str:
    """Break a short label into lines of at most ``width`` characters, at spaces."""
    return "\n".join(textwrap.wrap(text, width=width))
