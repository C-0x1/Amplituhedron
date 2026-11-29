"""Gallery figures: overview and brand (hero banner, architecture, pipeline, features, modules, statuses)."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Polygon

from amplituhedron.core.features import feature_status
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.mapping import image_point
from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _overview_data as data
from amplituhedron.viz.palette import (
    COBALT,
    CYAN,
    FOAM,
    HAIRLINE,
    INK,
    MUTED,
    SEQUENTIAL,
    SKY,
    TEXT,
    VERMILION,
    sequential_cmap,
    splash_cmap,
)

__all__ = ["architecture_layers", "feature_tiles", "hero", "module_map", "pipeline", "status_legend"]


@figure(
    "hero",
    "Amplituhedron: a laboratory for positive geometry",
    "Images Y = C Z of 1500 sampled totally positive matrices for n = 7, k = 2, m = 2, projected from four "
    "chart coordinates to two. The picture is a projection of a finite sample, not the amplituhedron itself.",
    "The wordmark Amplituhedron on a dark blue gradient, beside a cloud of light points in a curved shape.",
)
def hero() -> Figure:
    """Hero banner: a projected point cloud of an amplituhedron on the splash gradient, with the wordmark."""
    fig = cv.canvas(dark=True)
    back = fig.add_axes((0, 0, 1, 1))
    x, y = np.meshgrid(np.linspace(0, 1, 320), np.linspace(0, 1, 180))
    glow = np.exp(-(((x - 0.74) / 0.28) ** 2 + ((y - 0.46) / 0.42) ** 2))
    shade = 0.03 + 0.14 * x + 0.08 * (1 - y) + 0.2 * glow
    back.imshow(
        shade, cmap=splash_cmap(), vmin=0, vmax=1, aspect="auto", origin="lower", interpolation="bicubic"
    )
    back.axis("off")

    points = data.hero_cloud()
    height = (points[:, 1] - points[:, 1].min()) / np.ptp(points[:, 1])
    ax = cv.panel(fig, (5.7, 0.95, 5.8, 5.0))
    ax.patch.set_alpha(0)
    ax.scatter(points[:, 0], points[:, 1], s=80, color=CYAN, alpha=0.03, linewidths=0)
    colours = splash_cmap()(0.72 + 0.28 * height)
    ax.scatter(points[:, 0], points[:, 1], s=5.5, color=colours, linewidths=0)
    ax.axis("off")

    fig.text(cv.LEFT, 0.665, "Amplituhedron", fontsize=50, fontweight="bold", color=FOAM, va="center")
    fig.text(cv.LEFT, 0.53, "A laboratory for positive geometry", fontsize=19, color=FOAM, va="center")
    topics = "positive Grassmannians · positroids · canonical forms · amplitudes"
    fig.text(cv.LEFT, 0.42, topics, fontsize=11.5, color=SKY, va="center")
    promise = "exact arithmetic, and a status label on every result"
    fig.text(cv.LEFT, 0.355, promise, fontsize=11.5, color=SKY, va="center")
    chart = "principal components of 1500 sampled points of A(n=7, k=2, m=2), four chart coordinates to two"
    cv.projection_note(fig, chart, dark=True)
    return fig


@figure(
    "architecture_layers",
    "The sub-packages in six layers",
    "The sub-packages of the library, grouped by role, with the number of public modules in each. "
    "The mathematical engines sit below the research tools and the interfaces.",
    "Six stacked rows of labelled tiles, from Foundation at the bottom to Interfaces at the top.",
)
def architecture_layers() -> Figure:
    """Layer diagram of the engines, from the foundation up to the interfaces."""
    fig = cv.canvas()
    counts = data.module_counts()
    title = f"{len(counts)} sub-packages in six layers, {sum(counts.values())} modules"
    cv.heading(fig, title, "The engines are at the bottom. Research tools and interfaces are built on them.")
    ax = cv.inches(fig)
    left, right, top, row, gap = 2.45, 11.45, 5.55, 0.8, 0.1
    for index, (layer, packages) in enumerate(data.LAYERS):
        y = top - (index + 1) * row
        colour = SEQUENTIAL[min(index, len(SEQUENTIAL) - 1)]
        ax.text(left - 0.25, y + (row - gap) / 2, layer, ha="right", va="center", fontsize=10.5, color=TEXT)
        width = (right - left - gap * (len(packages) - 1)) / len(packages)
        for position, (name, role) in enumerate(packages):
            x = left + position * (width + gap)
            cv.card(ax, x, y, width, row - gap)
            cv.bar(ax, x + 0.1, y + 0.13, 0.07, row - gap - 0.26, colour)
            ax.text(x + 0.3, y + 0.46, name, fontsize=11.5, fontweight="bold", color=TEXT, va="center")
            ax.text(x + 0.3, y + 0.2, role, fontsize=8.5, color=MUTED, va="center")
            count = str(counts[name])
            ax.text(x + width - 0.12, y + 0.46, count, fontsize=9, color=MUTED, ha="right", va="center")
    ends = ((0.62, top - 0.1), (0.62, top - 6 * row + 0.05))
    ax.add_patch(FancyArrowPatch(*ends, arrowstyle="-|>", mutation_scale=11, color=MUTED, linewidth=1))
    ax.text(0.42, top - 3 * row, "depends on", rotation=90, fontsize=9, color=MUTED, ha="center", va="center")
    cv.note(
        fig,
        "The number in each tile is its count of public modules, read from the source tree at render time.",
    )
    return fig


def _weights_strip(fig: Figure, rect: tuple[float, float, float, float], weights: list[Fraction]) -> None:
    """A row of shaded cells with the entries of a positive 1 x n matrix written in them."""
    cells = cv.panel(fig, rect)
    largest = float(max(weights))
    cells.imshow(
        [[float(value) for value in weights]], cmap=sequential_cmap(), vmin=0, vmax=largest, aspect="auto"
    )
    for position, value in enumerate(weights):
        colour = FOAM if float(value) > largest / 3 else TEXT
        cells.text(position, 0, str(value), ha="center", va="center", fontsize=10, color=colour)
    cells.set_xticks(range(len(weights)), [f"c{index + 1}" for index in range(len(weights))], fontsize=8)
    cells.set_yticks([])
    cells.tick_params(length=0)
    cells.grid(False)
    for spine in cells.spines.values():
        spine.set_visible(False)


@figure(
    "pipeline",
    "From a positive matrix to an amplitude in four steps",
    "The chain of constructions the library implements, drawn for k = 1 and m = 2, where the amplituhedron "
    "is a polygon: a positive matrix C, its image Y = C Z, the canonical form of the polygon, and the "
    "amplitude read from the form. Each step names the status of its results.",
    "Four cards joined by arrows: a row of numbers, a pentagon with a point, a shaded pentagon, a formula.",
)
def pipeline() -> Figure:
    """Flow diagram C -> Y = C Z -> canonical form -> amplitude."""
    fig = cv.canvas()
    subtitle = "Drawn for k = 1, m = 2, where the amplituhedron is a convex polygon."
    cv.heading(fig, "From a positive matrix to an amplitude in four steps", subtitle)
    ax = cv.inches(fig)
    width, gap, bottom, height = 2.55, 0.34, 0.75, 4.75
    lefts = [0.55 + index * (width + gap) for index in range(4)]
    for x, (title, text, status, modules) in zip(lefts, data.STEPS, strict=True):
        cv.card(ax, x, bottom, width, height)
        ax.text(
            x + 0.18, bottom + height - 0.3, title, fontsize=12, fontweight="bold", color=TEXT, va="center"
        )
        ax.text(x + 0.18, bottom + 1.12, text, fontsize=9, color=TEXT, va="center", linespacing=1.4)
        ax.text(x + 0.18, bottom + 0.52, f"status: {status}", fontsize=8.5, color=MUTED, va="center")
        ax.text(x + 0.18, bottom + 0.27, f"modules: {modules}", fontsize=8.5, color=MUTED, va="center")
    for x in lefts[:-1]:
        ends = ((x + width + 0.03, bottom + 2.95), (x + width + gap - 0.03, bottom + 2.95))
        ax.add_patch(FancyArrowPatch(*ends, arrowstyle="-|>", mutation_scale=12, color=INK, linewidth=1.2))

    weights = sample_positive(1, 5, "bridge", seed=4).matrix[0]
    _weights_strip(fig, (lefts[0] + 0.25, bottom + 2.6, width - 0.5, 0.7), weights)
    ax.text(lefts[0] + width / 2, bottom + 3.5, "a 1 × 5 matrix", fontsize=8.5, color=MUTED, ha="center")

    vertices, form, extent = data.pentagon_form()
    point = image_point([weights], moment_curve_data([-2, -1, 0, 1, 2], 3)).value[0]
    position = (float(point[1] / point[0]), float(point[2] / point[0]))
    polygon = cv.panel(fig, (lefts[1] + 0.3, bottom + 1.55, width - 0.6, 2.5))
    polygon.add_patch(Polygon(vertices, closed=True, facecolor=FOAM, edgecolor=INK, linewidth=1.2))
    polygon.scatter(vertices[:, 0], vertices[:, 1], s=22, color=INK, zorder=3)
    polygon.scatter(*position, s=46, color=VERMILION, marker="x", linewidths=2, zorder=4)
    polygon.annotate("Y", position, xytext=(7, 4), textcoords="offset points", fontsize=10, color=TEXT)
    shaded = cv.panel(fig, (lefts[2] + 0.3, bottom + 1.55, width - 0.6, 2.5))
    outline = shaded.add_patch(Polygon(vertices, closed=True, facecolor="none", edgecolor=INK, linewidth=1.2))
    image = shaded.imshow(form, extent=extent, origin="lower", cmap=sequential_cmap(), aspect="auto")
    image.set_clim(0.2, 2.4)
    image.set_clip_path(outline)
    for axes in (polygon, shaded):
        axes.set_xlim(extent[0], extent[1])
        axes.set_ylim(extent[2], extent[3])
        axes.axis("off")
    brackets = r"\langle 1\,2\rangle\langle 2\,3\rangle\cdots\langle n\,1\rangle"
    formula = rf"$A_n=\dfrac{{\langle i\,j\rangle^4}}{{{brackets}}}$"
    centre = lefts[3] + width / 2
    ax.text(centre, bottom + 3.2, formula, fontsize=13, color=TEXT, ha="center", va="center")
    claim = "NMHV tree = canonical function\nof the cyclic polytope C(n, 4)"
    ax.text(centre, bottom + 2.2, claim, fontsize=9, color=MUTED, ha="center", va="center", linespacing=1.4)
    cv.note(
        fig,
        "Step 2 is a theorem for m = 1 and m = 2 and conjectural for m = 4. Step 4 is conjectural for k > 1. "
        "The shading in step 3 is the logarithm of the canonical function.",
    )
    return fig


@figure(
    "feature_tiles",
    "Catalogue features by category",
    "Every feature in the catalogue of the library, grouped by category, with the number implemented. "
    "The counts are read from the catalogue when the figure is rendered.",
    "Two rows of tiles, one per feature category, each with a count and a thin progress bar.",
)
def feature_tiles() -> Figure:
    """Tiles of catalogue features by category with implemented counts."""
    fig = cv.canvas()
    rows = feature_status()
    total = Counter((row["kind"], row["category"]) for row in rows)
    done = Counter((row["kind"], row["category"]) for row in rows if row["status"] == "implemented")
    title = f"{sum(done.values())} of {len(rows)} catalogued features are implemented"
    cv.heading(fig, title, "One tile per category: features implemented, of features in the catalogue.")
    ax = cv.inches(fig)
    groups = (
        ("Mathematical engines and research tools", [key for key in sorted(total) if key[0] != "ai"]),
        ("Assistant features", [key for key in sorted(total) if key[0] == "ai"]),
    )
    left, right, gap, height = 0.55, 11.45, 0.12, 1.65
    for index, (label, keys) in enumerate(groups):
        top = 4.95 - index * 2.25
        count = sum(total[key] for key in keys)
        ax.text(left, top + 0.14, f"{label} · {count} features", fontsize=10.5, color=TEXT, va="bottom")
        width = (right - left - gap * (len(keys) - 1)) / len(keys)
        for position, key in enumerate(keys):
            x, y = left + position * (width + gap), top - height
            cv.card(ax, x, y, width, height)
            number, share = str(done[key]), f"of {total[key]}"
            ax.text(
                x + 0.14, y + height - 0.4, number, fontsize=22, fontweight="bold", color=TEXT, va="center"
            )
            ax.text(
                x + width - 0.14, y + height - 0.45, share, fontsize=9, color=MUTED, ha="right", va="center"
            )
            name = cv.wrap(str(key[1]).split(" · ")[-1], 18)
            ax.text(x + 0.14, y + height - 0.78, name, fontsize=8.5, color=TEXT, va="top", linespacing=1.3)
            cv.bar(ax, x + 0.14, y + 0.14, width - 0.28, 0.07, HAIRLINE)
            cv.bar(ax, x + 0.14, y + 0.14, (width - 0.28) * done[key] / total[key], 0.07, COBALT)
    cv.note(fig, "A feature counts as implemented when a module of the library declares its identifier.")
    return fig


@figure(
    "module_map",
    "Modules per sub-package",
    "The number of public modules in each sub-package, counted from the source tree. Every module has a "
    "test file of its own.",
    "Horizontal bars, one per sub-package, sorted from largest to smallest, each labelled with its count.",
)
def module_map() -> Figure:
    """Horizontal bars: modules per sub-package."""
    fig = cv.canvas()
    counts = dict(sorted(data.module_counts().items(), key=lambda item: (-item[1], item[0])))
    names = list(counts)
    largest = f"{names[0]} and {names[1]} are the largest"
    title = f"{sum(counts.values())} modules in {len(counts)} sub-packages; {largest}"
    subtitle = "Public modules per sub-package. Each module is at most 400 lines and has its own test file."
    cv.heading(fig, title, subtitle)
    ax = cv.panel(fig, (1.75, 0.75, 9.6, 4.75))
    positions = np.arange(len(names))[::-1]
    ax.barh(positions, list(counts.values()), height=0.5, color=COBALT, linewidth=0)
    for position, value in zip(positions, counts.values(), strict=True):
        ax.text(value + 0.5, position, str(value), va="center", fontsize=9, color=TEXT)
    ax.set_yticks(positions, names, fontsize=10)
    ax.tick_params(axis="y", length=0, colors=TEXT)
    ax.set_xlim(0, max(counts.values()) * 1.06)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlabel("public modules")
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    return fig


@figure(
    "status_legend",
    "The seven status labels",
    "Every result of the library carries one of seven labels that say how it was obtained. The meter shows "
    "the rank the library uses when results are combined: a combined result inherits the weakest label.",
    "A table of seven rows: a meter of six pips, the name of a status label, its meaning and an example.",
)
def status_legend() -> Figure:
    """Legend of the epistemic status labels."""
    fig = cv.canvas()
    subtitle = (
        "Ordered from the strongest guarantee to the weakest. A combined result inherits the weakest label."
    )
    cv.heading(fig, "Every result carries one of seven status labels", subtitle)
    ax = cv.inches(fig)
    top, row = 5.2, 0.62
    for x, label in ((0.55, "strength"), (2.2, "label"), (4.25, "meaning"), (8.6, "example in the library")):
        ax.text(x, top + 0.12, label, fontsize=9, color=MUTED, va="bottom")
    ax.plot([0.55, 11.45], [top, top], color=HAIRLINE, linewidth=1)
    for index, status in enumerate(Status):
        y = top - (index + 0.5) * row
        shade = SEQUENTIAL[-1 - min(status.rank, 2 * len(SEQUENTIAL) - 2) // 2]
        for pip in range(6):
            cv.bar(ax, 0.55 + pip * 0.24, y - 0.09, 0.18, 0.18, shade if pip < 6 - status.rank else HAIRLINE)
        meaning, example = data.MEANINGS[status]
        ax.text(2.2, y, status.value, fontsize=12, fontweight="bold", color=TEXT, va="center")
        ax.text(4.25, y, cv.wrap(meaning, 50), fontsize=9.5, color=TEXT, va="center", linespacing=1.3)
        ax.text(8.6, y, cv.wrap(example, 34), fontsize=9.5, color=MUTED, va="center", linespacing=1.3)
        ax.plot([0.55, 11.45], [y - row / 2, y - row / 2], color=HAIRLINE, linewidth=0.6)
    cv.note(
        fig,
        "The meter is 6 minus the rank of the label in the library; theorem and exact share the top rank.",
    )
    return fig
