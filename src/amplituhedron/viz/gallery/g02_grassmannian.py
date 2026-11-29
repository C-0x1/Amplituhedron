"""Gallery figures: the positive Grassmannian (matrices, minors, the moment curve, margins, tests, floats)."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from amplituhedron.grassmannian.boundary_detector import boundary_distance
from amplituhedron.grassmannian.matrices import canonical_form
from amplituhedron.grassmannian.minimal_tests import test_savings
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.positivity import classify
from amplituhedron.grassmannian.vandermonde import moment_matrix
from amplituhedron.positroids.from_matrix import cell_of
from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.palette import (
    COBALT,
    FOAM,
    INK,
    MUTED,
    TEXT,
    VERMILION,
    diverging_cmap,
    series_color,
)

__all__ = [
    "float_vs_exact",
    "matrix_heatmap",
    "minimal_test",
    "minor_signs",
    "moment_curve",
    "positivity_margin",
]


def _approach(s: Any) -> list[list[Any]]:
    """A 2 x 4 matrix whose minor on columns 3, 4 equals ``s``: positive for s > 0, on the boundary at 0."""
    return [[1, 1, 1, 1], [1, 2, 3, 3 + s]]


def _float_minor_error(s: Fraction) -> float:
    """Relative error of the float64 minor ``(3 + s) - 3`` on columns 3, 4 of ``_approach(s)``.

    The 2 x 2 minor is evaluated by its formula in IEEE double precision, so the value is the same on
    every platform; a library determinant routine may round differently from one machine to the next.
    """
    row = [float(entry) for entry in _approach(s)[1]]
    approx = 1.0 * row[3] - 1.0 * row[2]
    return float(abs(Fraction(approx) - s) / s)


@figure(
    "matrix_heatmap",
    "A totally positive 3 x 6 matrix",
    "The reduced echelon form of the moment-curve matrix with parameters 1 to 6. Three of its entries are "
    "negative, and all twenty of its maximal minors are positive: positivity is a property of the minors.",
    "A heat map of a 3 by 6 matrix with signed integer entries, beside twenty bars for its positive minors.",
)
def matrix_heatmap() -> Figure:
    """Heat map of a totally positive 3 x 6 matrix."""
    fig = cv.canvas()
    matrix = canonical_form(moment_matrix(range(1, 7), 3))
    minors = maximal_minors(matrix)
    verdict = classify(matrix).value.replace("-", " ")
    title = "Total positivity is a property of the minors, not of the entries"
    subtitle = (
        f"Left: a {verdict} point of Gr(3, 6), in echelon form. Right: its {len(minors)} maximal minors."
    )
    cv.heading(fig, title, subtitle)
    left = cv.panel(fig, (0.75, 1.75, 5.2, 2.6))
    values = np.array([[float(entry) for entry in row] for row in matrix])
    limit = float(np.abs(values).max())
    left.imshow(values, cmap=diverging_cmap(), vmin=-limit, vmax=limit, aspect="auto")
    for (row, column), value in np.ndenumerate(values):
        colour = FOAM if abs(value) > 0.55 * limit else TEXT
        left.text(column, row, str(matrix[row][column]), ha="center", va="center", fontsize=13, color=colour)
    left.set_xticks(range(6), [str(index) for index in range(1, 7)])
    left.set_yticks(range(3), ["1", "2", "3"])
    left.tick_params(length=0)
    left.grid(False)
    for spine in left.spines.values():
        spine.set_visible(False)
    left.set_xlabel("column")
    left.set_title("entries: three are negative", loc="left", fontsize=10.5, color=TEXT)

    right = cv.panel(fig, (6.95, 1.15, 4.5, 3.9))
    labels = ["".join(str(index) for index in subset) for subset in minors]
    right.bar(
        range(len(minors)), [float(value) for value in minors.values()], width=0.55, color=COBALT, linewidth=0
    )
    right.set_xticks(range(len(minors)), labels, fontsize=7.5, rotation=90)
    right.set_xlabel("columns of the minor")
    right.set_ylabel("value of the minor")
    right.grid(axis="x", visible=False)
    right.set_axisbelow(True)
    right.set_title(f"minors: all {len(minors)} are positive", loc="left", fontsize=10.5, color=TEXT)
    cv.note(
        fig, "The colour of an entry encodes its sign and size; the number is always written in the cell."
    )
    return fig


def _sign_row(ax: Any, y: float, matrix: Any, label: str) -> None:
    """One row of tiles: the column subset of each maximal minor with its sign written out."""
    minors = maximal_minors(matrix)
    cell = cell_of(matrix)
    verdict = classify(matrix).value.replace("-", " ")
    ax.text(0.55, y + 1.55, label, fontsize=11.5, fontweight="bold", color=TEXT, va="center")
    detail = f"{verdict}; positroid cell of dimension {cell.dimension()}"
    ax.text(0.55, y + 1.28, detail, fontsize=9.5, color=MUTED, va="center")
    width, gap = 0.98, 0.11
    for position, (subset, value) in enumerate(minors.items()):
        x = 0.55 + position * (width + gap)
        positive = value > 0
        cv.card(
            ax, x, y, width, 1.0, face=COBALT if positive else "#FFFFFF", edge=COBALT if positive else MUTED
        )
        ink = FOAM if positive else TEXT
        name = "".join(str(index) for index in subset)
        ax.text(x + width / 2, y + 0.66, f"p{name}", fontsize=11, color=ink, ha="center", va="center")
        sign = "+" if positive else ("0" if value == 0 else "−")
        ax.text(
            x + width / 2, y + 0.3, sign, fontsize=15, fontweight="bold", color=ink, ha="center", va="center"
        )


@figure(
    "minor_signs",
    "Signs of the maximal minors, inside and on the boundary",
    "The ten maximal minors of two points of the positive Grassmannian Gr(2, 5). In the interior every minor "
    "is positive. On a boundary cell some minors vanish, and no minor changes sign.",
    "Two rows of ten tiles, each naming a minor with a plus sign or a zero; the second row has two zeros.",
)
def minor_signs() -> Figure:
    """Sign tiles of all maximal minors for a positive and a boundary point."""
    fig = cv.canvas()
    title = "On the boundary some minors vanish; none changes sign"
    cv.heading(fig, title, "The ten maximal minors of two points of the positive Grassmannian Gr(2, 5).")
    ax = cv.inches(fig)
    _sign_row(ax, 3.55, moment_matrix([1, 2, 3, 4, 5], 2), "An interior point: columns on the moment curve")
    _sign_row(
        ax,
        1.25,
        [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]],
        "A boundary point: columns 1, 2 parallel and 4, 5 parallel",
    )
    cv.note(fig, "A filled tile with + is a positive minor; an empty tile with 0 is a minor that vanishes.")
    return fig


@figure(
    "moment_curve",
    "The moment curve",
    "The curve t -> (t, t^2, t^3) with six sample points. Any points on it, taken in order, are positive "
    "external data: every ordered maximal minor is a Vandermonde determinant.",
    "A rising space curve in three dimensions with six numbered points and thin lines to the base plane.",
)
def moment_curve() -> Figure:
    """The moment curve in three dimensions with the sample points."""
    fig = cv.canvas()
    title = "Points on the moment curve are positive data, for every choice of parameters"
    cv.heading(fig, title, "The curve t → (t, t², t³) and six sample points, t = 0.2, 0.4, ..., 1.2.")
    ax: Any = cv.panel(fig, (0.2, 0.35, 6.9, 5.3), projection="3d")
    curve = np.linspace(0.0, 1.3, 200)
    ax.plot(curve, curve**2, curve**3, color=INK, linewidth=2)
    samples = [Fraction(index, 5) for index in range(1, 7)]
    points = np.array([[float(t), float(t) ** 2, float(t) ** 3] for t in samples])
    for index, (x, y, z) in enumerate(points, start=1):
        ax.plot([x, x], [y, y], [0, z], color=MUTED, linewidth=0.7)
        ax.text(x, y, z + 0.14, str(index), fontsize=10, color=TEXT, ha="center")
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=34, color=COBALT, depthshade=False)
    ax.set_xlabel("t")
    ax.set_ylabel("t²")
    ax.set_zlabel("t³")
    ax.view_init(elev=20, azim=-58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.line.set_color(MUTED)
    text = cv.inches(fig)
    data = moment_matrix(samples, 4)
    minors = maximal_minors(data)
    smallest, largest = min(minors.values()), max(minors.values())
    lines = (
        ("Rows (1, t, t², t³)", TEXT, 11.5, "bold"),
        ("give a 6 × 4 matrix of external data.", TEXT, 10, "normal"),
        ("", TEXT, 10, "normal"),
        (f"All {len(minors)} ordered 4 × 4 minors are positive:", TEXT, 10, "normal"),
        (f"smallest {smallest}", MUTED, 10, "normal"),
        (f"largest {largest}", MUTED, 10, "normal"),
        ("", TEXT, 10, "normal"),
        ("Each minor is a Vandermonde determinant,", TEXT, 10, "normal"),
        ("a product of differences of parameters.", TEXT, 10, "normal"),
    )
    for row, (line, colour, size, weight) in enumerate(lines):
        text.text(7.55, 4.6 - 0.33 * row, line, fontsize=size, color=colour, fontweight=weight, va="center")
    cv.note(fig, "A perspective drawing of a curve in three dimensions; the minors on the right are exact.")
    return fig


@figure(
    "positivity_margin",
    "Distance to the boundary along a path",
    "The smallest non-zero scaled minor of a 2 x 4 matrix whose minor on columns 3 and 4 equals s, for s "
    "from 1 down to 1/4096. The values are exact; the margin falls in proportion to s.",
    "A straight falling line on logarithmic axes, with one marked point for each of thirteen values of s.",
)
def positivity_margin() -> Figure:
    """Boundary distance along a path approaching a boundary stratum."""
    fig = cv.canvas()
    steps = [Fraction(1, 2**exponent) for exponent in range(13)]
    margins = [boundary_distance(_approach(s)) for s in steps]
    limit = cell_of(_approach(0))
    title = "The margin of positivity falls in proportion to the distance from the boundary"
    subtitle = "Exact smallest scaled minor of C(s), where the minor on columns 3, 4 equals s."
    cv.heading(fig, title, subtitle)
    ax = cv.panel(fig, (1.0, 1.15, 6.6, 4.25))
    ax.loglog(
        [float(s) for s in steps],
        [float(margin) for margin in margins],
        color=COBALT,
        marker="o",
        markersize=5,
    )
    ax.set_xlabel("s, the minor on columns 3, 4")
    ax.set_ylabel("smallest scaled minor")
    ax.invert_xaxis()
    ax.annotate(
        "towards the boundary",
        (float(steps[6]), float(margins[6])),
        xytext=(18, 22),
        textcoords="offset points",
        fontsize=9.5,
        color=TEXT,
        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8},
    )
    text = cv.inches(fig)
    lines = (
        ("C(s)  =", TEXT, "bold"),
        ("1    1    1    1", TEXT, "normal"),
        ("1    2    3    3 + s", TEXT, "normal"),
        ("", TEXT, "normal"),
        (f"s = 1:  margin {margins[0]}", MUTED, "normal"),
        (f"s = 1/4096:  margin {margins[-1]}", MUTED, "normal"),
        ("", TEXT, "normal"),
        ("At s = 0 the point lies on a boundary", TEXT, "normal"),
        (f"cell of dimension {limit.dimension()}, one less than", TEXT, "normal"),
        ("the top cell.", TEXT, "normal"),
    )
    for row, (line, colour, weight) in enumerate(lines):
        text.text(8.2, 4.9 - 0.34 * row, line, fontsize=10.5, color=colour, fontweight=weight, va="center")
    cv.note(
        fig,
        "Scaled minor: a minor divided by the largest minor of the same matrix.",
    )
    return fig


@figure(
    "minimal_test",
    "The minimal positivity test against all minors",
    "The number of maximal minors of a k x n matrix, and the number of minors in the minimal test of total "
    "positivity, k(n - k) + 1, for k = 2, 3, 4. The vertical axis is logarithmic.",
    "Three panels, each with a steep curve for all minors and a nearly flat curve for the minimal test.",
)
def minimal_test() -> Figure:
    """All C(n, k) minors against the k(n - k) + 1 minimal test for growing n."""
    fig = cv.canvas()
    last = test_savings(4, 16)
    title = f"For Gr(4, 16), {last['minimal']} minors decide positivity instead of {last['full']}"
    subtitle = "All maximal minors against the minimal test with k(n − k) + 1 minors, which is a cluster."
    cv.heading(fig, title, subtitle)
    for index, k in enumerate((2, 3, 4)):
        ax = cv.panel(fig, (0.95 + index * 3.6, 1.15, 3.0, 4.05))
        sizes = list(range(2 * k, 17))
        rows = [test_savings(k, n) for n in sizes]
        for series, (key, label) in enumerate((("full", "all minors"), ("minimal", "minimal test"))):
            values = [row[key] for row in rows]
            ax.semilogy(sizes, values, color=series_color(series), marker="o", markersize=3.5)
            offset = (0, 9) if series == 0 else (0, -18)
            ax.annotate(
                label,
                (sizes[-1], values[-1]),
                xytext=offset,
                textcoords="offset points",
                fontsize=9,
                color=TEXT,
                ha="right",
            )
        ax.set_ylim(1, 4000)
        ax.set_xlabel("n")
        ax.set_title(f"k = {k}", loc="left", fontsize=11, color=TEXT)
        if index == 0:
            ax.set_ylabel("number of minors")
        else:
            ax.tick_params(labelleft=False)
    cv.note(
        fig,
        "Both tests decide total positivity. Only the full list classifies boundary points.",
    )
    return fig


@figure(
    "float_vs_exact",
    "float64 minors against exact minors",
    "The relative error of the float64 value of a minor that equals s exactly, as s decreases along a path "
    "to the boundary. The error grows like the machine epsilon divided by s, and reaches 1 when the float "
    "value is zero.",
    "A rising line of points on logarithmic axes that follows a dashed guide and stops at relative error 1.",
)
def float_vs_exact() -> Figure:
    """Relative error of float64 minors against exact minors."""
    fig = cv.canvas()
    steps = [Fraction(1, 10**exponent) for exponent in range(1, 19)]
    errors = [_float_minor_error(s) for s in steps]
    lost = next(float(s) for s, error in zip(steps, errors, strict=True) if error >= 1)
    title = "float64 loses a small minor: the relative error grows like 1/s"
    subtitle = "Relative error of the float64 minor on columns 3, 4 of C(s), against its exact value s."
    cv.heading(fig, title, subtitle)
    ax = cv.panel(fig, (1.0, 1.15, 7.0, 4.25))
    xs = np.array([float(s) for s in steps])
    epsilon = float(np.finfo(float).eps)
    ax.loglog(xs, epsilon / xs, color=MUTED, linewidth=1, linestyle="--")
    ax.loglog(xs, np.maximum(errors, 1e-18), color=COBALT, marker="o", markersize=5, linewidth=1.2)
    ax.axhline(1.0, color=VERMILION, linewidth=1)
    ax.set_ylim(1e-17, 30)
    ax.invert_xaxis()
    ax.set_xlabel("s, the exact value of the minor")
    ax.set_ylabel("relative error of the float64 minor")
    ax.annotate(
        "guide: machine epsilon / s",
        (1e-10, epsilon / 1e-10),
        xytext=(-12, 16),
        textcoords="offset points",
        fontsize=9.5,
        color=TEXT,
        ha="right",
    )
    ax.annotate(
        "relative error 1: the sign is lost",
        (1e-1, 1.0),
        xytext=(4, 6),
        textcoords="offset points",
        fontsize=9.5,
        color=TEXT,
    )
    text = cv.inches(fig)
    lines = (
        ("What the picture says", TEXT, "bold"),
        ("The exact minor is s > 0 for every point.", TEXT, "normal"),
        ("In float64 it is (3 + s) − 3, and 3 + s is rounded", TEXT, "normal"),
        ("to the nearest float: hence the steps.", TEXT, "normal"),
        ("", TEXT, "normal"),
        (f"From s = {lost:.0e} the float value is 0:", TEXT, "normal"),
        ("an interior point looks like a boundary point.", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Exact arithmetic has no such threshold.", MUTED, "normal"),
    )
    for row, (line, colour, weight) in enumerate(lines):
        text.text(8.45, 4.9 - 0.34 * row, line, fontsize=10, color=colour, fontweight=weight, va="center")
    cv.note(
        fig,
        "Each point compares one float64 evaluation with exact rational arithmetic. Status: numeric.",
    )
    return fig
