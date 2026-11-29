"""Private helpers shared by the plotting modules: axes creation, styling and disclaimers."""

from __future__ import annotations

import textwrap
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from amplituhedron.viz.palette import MUTED, PAPER, TEXT

__all__: list[str] = []

CHARACTERS_PER_INCH = 16  # of the 8-point disclaimer, so that it wraps inside the figure

PROJECTION_NOTE = (
    "Projection: this picture shows a shadow of a higher-dimensional object, not the object itself."
)


def axes_for(ax: Axes | None, size: tuple[float, float] = (6.0, 4.0)) -> tuple[Any, Axes]:
    """The figure and axes to draw on: the supplied axes, or a new branded figure."""
    if ax is not None:
        return ax.figure, ax
    fig, new_ax = plt.subplots(figsize=size)
    fig.patch.set_facecolor(PAPER)
    new_ax.set_facecolor(PAPER)
    style(new_ax)
    return fig, new_ax


def style(ax: Axes) -> None:
    """Recessive axes: no top or right spine, hairline grid, muted ticks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(True, color="#D5DEEE", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT)


def result(fig: Figure, ax: Axes, supplied: Axes | None) -> Any:
    """Return the axes when the caller supplied them, otherwise the figure."""
    return ax if supplied is not None else fig


def annotate_projection(ax: Axes, projection: str) -> None:
    """Write the projection disclaimer under the axes (or under the figure for three-dimensional axes)."""
    figure: Any = ax.figure
    while not hasattr(figure, "get_size_inches"):  # a subfigure: climb to the figure that has a size
        figure = figure.figure
    width = max(40, int(figure.get_size_inches()[0] * CHARACTERS_PER_INCH))
    text = textwrap.fill(f"{PROJECTION_NOTE} Chart: {projection}.", width=width)
    if ax.name == "3d":
        ax.figure.text(0.02, 0.02, text, fontsize=8, color=MUTED, va="bottom")
        return
    ax.text(0.0, -0.14, text, transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
