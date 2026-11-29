"""Gallery figures: canonical forms (a heat map, spurious poles, residues, the adjoint, independence)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from matplotlib.figure import Figure

from amplituhedron.forms import polytope
from amplituhedron.forms.adjoint import adjoint_degree, vanishes_on_residual_points
from amplituhedron.forms.polytope import canonical_function, independence_check
from amplituhedron.forms.simplex import simplex_function
from amplituhedron.tree.cyclic_polytope import fan_triangulation
from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _forms_support as fs
from amplituhedron.viz.gallery._amplituhedron_data import PENTAGON
from amplituhedron.viz.palette import (
    CATEGORICAL_LIGHT,
    COBALT,
    HAIRLINE,
    INK,
    MUTED,
    TEXT,
    VERMILION,
    sequential_cmap,
)

__all__ = [
    "adjoint_curve",
    "form_heatmap",
    "independence",
    "positivity_profile",
    "residues",
    "spurious_poles",
]

Lines = tuple[tuple[str, str, str], ...]
CHART = "Chart: a point (1, y₁, y₂) is drawn at (y₁, y₂)."
POINT = (Fraction(1), Fraction(7), Fraction(4))  # an interior point of the pentagon
HEIGHT = Fraction(5)  # the horizontal line of the profile


@figure(
    "form_heatmap",
    "Canonical function of a pentagon",
    "The canonical function of a convex pentagon on a logarithmic colour scale. It is positive everywhere "
    "inside and grows without bound towards each of the five edges, where the canonical form has its "
    "simple poles.",
    "A pentagon filled with a colour gradient that is light in the middle and dark along the edges.",
)
def form_heatmap() -> Figure:
    """Canonical function of a pentagon."""
    fig = cv.canvas()
    extent, values = fs.heat_map(420)
    centre = canonical_function(POINT, PENTAGON)
    positive = bool(np.nanmin(values) > 0)
    title = "The canonical function of a pentagon is positive inside and infinite on every edge"
    cv.heading(fig, title, "Colour is log₁₀ of the function; the scale is cut off close to the edges.")
    ax = cv.panel(fig, (0.9, 0.8, 5.6, 4.65))
    image = ax.imshow(
        np.log10(values), origin="lower", extent=extent, cmap=sequential_cmap(), aspect="equal", vmax=1.0
    )
    fs.outline(ax)
    ax.set_xlim(-1.6, 13.6)
    ax.set_ylim(-1.3, 11.3)
    ax.scatter([float(POINT[1])], [float(POINT[2])], s=30, facecolors="#FFFFFF", edgecolors=INK, zorder=5)
    ax.text(float(POINT[1]) + 0.35, float(POINT[2]), "Y", fontsize=10.5, color=TEXT, va="center")
    bar = cv.panel(fig, (6.75, 1.5, 0.16, 3.2))
    colours = fig.colorbar(image, cax=bar)
    colours.set_label("log₁₀ of the canonical function", color=MUTED)
    colours.outline.set_visible(False)
    lines: Lines = (
        ("At the marked point Y = (1, 7, 4)", TEXT, "bold"),
        (f"the function equals {centre}, exactly", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("On the grid", TEXT, "bold"),
        (f"smallest value {np.nanmin(values):.3f}", TEXT, "normal"),
        (f"positive at every point inside: {'yes' if positive else 'no'}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("The poles sit on the five edge lines only.", MUTED, "normal"),
        ("Inside, the function is the area of the dual", MUTED, "normal"),
        ("polygon as seen from Y, up to a constant factor.", MUTED, "normal"),
    )
    cv.column(fig, 8.15, 4.75, lines)
    cv.note(fig, f"{CHART} The exact value is rational; the picture uses floating point (numeric).")
    return fig


@figure(
    "spurious_poles",
    "Spurious poles of a fan triangulation",
    "The three terms of the fan triangulation of a pentagon from vertex 1, along a vertical line that "
    "crosses the two chords of the fan. Each term has a pole on a chord; the poles cancel in the sum, "
    "which stays finite and positive.",
    "A pentagon with two dashed chords beside a plot of three curves with gaps and one smooth curve.",
)
def spurious_poles() -> Figure:
    """Spurious poles of one fan triangulation."""
    fig = cv.canvas()
    fan = fs.terms(1)
    chords = polytope.spurious_poles(PENTAGON, 1)
    names = " and ".join(fs.name(chord) for chord in chords)
    title = f"Each triangle has poles on the chords {names}; their sum has none"
    cv.heading(
        fig, title, "The fan from vertex 1, followed along the vertical line y₁ = 7 inside the pentagon."
    )
    left = cv.panel(fig, (0.55, 1.2, 3.9, 3.7))
    fs.outline(left, fill=COBALT)
    fs.chords(left, [triangle for triangle, _ in fan], colour=VERMILION, style=(0, (5, 3)))
    left.plot([7, 7], [0.5, 28 / 3], color=COBALT, linewidth=1.6, zorder=2)
    left.set_xlim(-1.8, 13.8)
    left.set_ylim(-1.6, 11.6)
    ax = cv.panel(fig, (5.4, 1.2, 5.9, 3.6))
    ys = np.linspace(0.75, 9.05, 1600)
    xs = np.full_like(ys, 7.0)
    limit = 2.4
    for index, (triangle, function) in enumerate(fan, start=1):
        label = f"triangle {fs.name(triangle)}"
        ax.plot(
            ys, fs.clip(function(xs, ys), limit), color=CATEGORICAL_LIGHT[index], linewidth=1.3, label=label
        )
    ax.plot(ys, fs.clip(fs.total()(xs, ys), limit), color=COBALT, linewidth=2.6, zorder=4, label="the sum")
    crossings = zip((4 - 0.3 * 7, 4 + 7 / 6), chords, strict=True)
    cv.vertical_marks(ax, [(x, f"chord {fs.name(chord)}") for x, chord in crossings])
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("y₂ along the line")
    ax.set_ylabel("value of the term")
    cv.legend_row(ax, 4)
    cv.note(
        fig,
        "Dashed red lines in the pentagon are the chords; the blue segment is the line of the plot. "
        "Curves are cut where they leave the frame.",
    )
    return fig


@figure(
    "residues",
    "Residues of the canonical form of a triangle",
    "The canonical form of a triangle has a simple pole on each edge. Its residue on an edge is the "
    "canonical form of that edge, an interval, and the residues of that form at the two ends of the edge "
    "are plus one and minus one.",
    "A triangle with a formula beside each edge and the numbers plus one and minus one at each corner.",
)
def residues() -> Figure:
    """Residue structure of the triangle form."""
    fig = cv.canvas()
    structure = fs.triangle_residues()
    leading = [value for case in structure for value in case["leading"].values()]
    title = f"Residues of a triangle: {len(structure)} edges, then {len(leading)} corners, each ±1"
    cv.heading(
        fig,
        title,
        "The form is dy₁ ∧ dy₂ / (y₁ y₂ (1 − y₁ − y₂)) on the triangle with corners (0, 0), (1, 0), (0, 1).",
    )
    ax = cv.panel(fig, (0.8, 0.75, 5.4, 4.6))
    fs.draw_triangle(ax, structure)
    plus = sum(value == 1 for value in leading)
    rows: list[tuple[str, str, str]] = [("Residue on each edge, and at its two ends", TEXT, "bold")]
    for case in structure:
        ends = ", ".join(
            f"{'+1' if value == 1 else '−1'} at corner {v}" for v, value in case["leading"].items()
        )
        rows.append((f"edge {fs.name(case['edge'])}:   {case['form']}", TEXT, "normal"))
        rows.append((f"      {ends}", TEXT, "normal"))
    rows.extend(
        [
            ("", TEXT, "normal"),
            (f"{plus} leading residues are +1 and {len(leading) - plus} are −1.", TEXT, "normal"),
            ("", TEXT, "normal"),
            ("This is the recursive definition of a canonical", MUTED, "normal"),
            ("form: each residue is the form of a boundary,", MUTED, "normal"),
            ("down to points, whose form is ±1.", MUTED, "normal"),
        ]
    )
    cv.column(fig, 6.75, 4.95, tuple(rows), step=0.33)
    cv.note(fig, "The sign at a corner depends on the order in which the two residues are taken.")
    return fig


@figure(
    "adjoint_curve",
    "The adjoint curve of a pentagon",
    "The numerator of the canonical function of a pentagon is its adjoint, a polynomial of degree two. "
    "Its zero set is the conic through the five points where the lines of non-adjacent edges meet. The "
    "conic stays outside the pentagon.",
    "A pentagon with its five edge lines extended, five marked crossing points and an ellipse through them.",
)
def adjoint_curve() -> Figure:
    """Adjoint curve of a pentagon through its residual points."""
    fig = cv.canvas()
    residual = fs.residual_points()
    degree = adjoint_degree(PENTAGON)
    vanishes = vanishes_on_residual_points(PENTAGON)
    title = f"The adjoint of a pentagon is the conic through its {len(residual)} residual points"
    cv.heading(
        fig, title, "Residual points are the crossings of the lines of edges that do not share a vertex."
    )
    ax = cv.panel(fig, (0.6, 0.7, 6.3, 4.75))
    low, high = np.array([-47.0, -8.0]), np.array([38.0, 56.0])
    for a, b in fs.EDGES:
        start, end = fs.POINTS[a - 1], fs.POINTS[b - 1]
        reach = np.array([start + s * (end - start) for s in (-20.0, 20.0)])
        ax.plot(reach[:, 0], reach[:, 1], color=HAIRLINE, linewidth=1.0, zorder=1)
    xs, ys = np.linspace(low[0], high[0], 500), np.linspace(low[1], high[1], 500)
    ax.contour(xs, ys, fs.adjoint_field(xs, ys), levels=[0.0], colors=[COBALT], linewidths=1.8)
    fs.outline(ax, labels=False, fill=COBALT)
    centre = np.mean([point for _, point in residual], axis=0)
    for (first, second), (x, y) in residual:
        ax.scatter([x], [y], s=46, facecolors="#FFFFFF", edgecolors=VERMILION, linewidths=1.8, zorder=5)
        away = np.array([x, y]) - centre
        away = 3.2 * away / np.linalg.norm(away)
        side = "left" if away[0] > 0 else "right"
        label = f"{fs.name(first)} ∩ {fs.name(second)}"
        ax.text(x + away[0], y + away[1], label, fontsize=8.5, color=TEXT, ha=side, va="center")
    ax.text(-4.8, 44.5, "adjoint = 0", fontsize=10, color=TEXT, ha="center", va="center")
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_aspect("equal")
    ax.axis("off")
    lines: Lines = (
        ("The adjoint", TEXT, "bold"),
        (f"degree {degree} = n − 3 for n = 5", TEXT, "normal"),
        (
            f"zero at all {len(residual)} residual points: {'yes' if vanishes else 'no'} (exact)",
            TEXT,
            "normal",
        ),
        ("", TEXT, "normal"),
        ("The canonical function", TEXT, "bold"),
        ("adjoint ÷ product of the five edge brackets", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Five points fix a conic, so the adjoint is determined", MUTED, "normal"),
        ("by the edges alone. Its zeros cancel the poles that", MUTED, "normal"),
        ("the denominator would have at the residual points.", MUTED, "normal"),
    )
    cv.column(fig, 7.35, 4.75, lines)
    cv.note(fig, f"{CHART} Grey lines are the edge lines; the pentagon is the small shaded region.")
    return fig


@figure(
    "independence",
    "Two triangulations with equal sums",
    "The canonical function of a pentagon at one interior point, computed from two different fan "
    "triangulations. The terms differ and some are negative, but both sums are the same exact rational "
    "number.",
    "Two rows, each with a small triangulated pentagon and three horizontal bars that end at the same line.",
)
def independence() -> Figure:
    """Two triangulations, term by term, with equal sums."""
    fig = cv.canvas()
    report = independence_check(POINT, PENTAGON)
    value = report.value["value"]
    agree = report.value["independent"]
    title = f"Two triangulations, different terms, one sum: {value}"
    cv.heading(
        fig,
        title,
        f"The canonical function at Y = (1, 7, 4). All five fans agree: {'yes' if agree else 'no'} "
        f"(status: {report.status.value}).",
    )
    text = cv.inches(fig)
    for row, ref in enumerate((1, 3)):
        bottom = 3.25 - row * 2.4
        triangles = fan_triangulation(5, 2, ref)
        small = cv.panel(fig, (0.55, bottom, 2.3, 2.05))
        fs.outline(small, fill=COBALT, font=9)
        fs.chords(small, triangles)
        small.scatter([float(POINT[1])], [float(POINT[2])], s=26, color=VERMILION, zorder=5)
        small.set_xlim(-2.2, 14.2)
        small.set_ylim(-1.8, 11.8)
        text.text(
            1.7, bottom - 0.12, f"fan from vertex {ref}", fontsize=9.5, color=MUTED, ha="center", va="center"
        )
        ax = cv.panel(fig, (4.45, bottom + 0.2, 5.4, 1.75))
        running = Fraction(0)
        for slot, triangle in enumerate(triangles):
            term = simplex_function(POINT, PENTAGON, triangle)
            colour = COBALT if term > 0 else VERMILION
            ax.barh(2 - slot, float(term), left=float(running), height=0.5, color=colour, linewidth=0)
            running += term
            text.text(
                4.3,
                bottom + 0.2 + 1.75 * (2 - slot + 0.5) / 3,
                f"{fs.name(triangle)}   {str(term).replace('-', '−')}",
                fontsize=9.5,
                color=TEXT,
                ha="right",
                va="center",
            )
            if slot < 2:
                ax.plot([float(running)] * 2, [2 - slot - 0.25, 1 - slot + 0.25], color=MUTED, linewidth=0.8)
        ax.axvline(float(value), color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_ylim(-0.5, 2.5)
        ax.set_xlim(-0.12, 0.56)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        if row == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("running sum of the terms")
        text.text(
            10.05,
            bottom + 1.08,
            f"sum = {running}",
            fontsize=10.5,
            fontweight="bold",
            color=TEXT,
            va="center",
        )
    cv.note(
        fig,
        "Each bar starts where the previous one ends. Blue terms are positive, red terms negative; the "
        "dashed line is the common sum. Y is the red point.",
    )
    return fig


@figure(
    "positivity_profile",
    "The canonical function along a line",
    "The canonical function of a pentagon along a horizontal line. Between the two edges that the line "
    "crosses, inside the pentagon, the function is positive. It has a simple pole at each edge line and "
    "changes sign there; outside the pentagon its sign is not controlled.",
    "A curve with four vertical gaps; the stretch between the two middle gaps is shaded and lies above zero.",
)
def positivity_profile() -> Figure:
    """The canonical function along a line through the polygon."""
    fig = cv.canvas()
    crossings = fs.edge_crossings(HEIGHT)
    low, high = -6.0, 21.5
    shown = {edge: x for edge, x in crossings.items() if low < x < high}
    xs = np.linspace(low, high, 4000)
    inner = fs.inside(np.column_stack([xs, np.full_like(xs, float(HEIGHT))]))
    enter, leave = float(xs[inner][0]), float(xs[inner][-1])
    limit = 150.0
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.asarray(fs.total()(xs, np.full_like(xs, float(HEIGHT))), dtype=float)
    positive_inside = bool(np.nanmin(values[inner]) > 0)
    title = f"Positive between the two edges, with a simple pole at each of {len(shown)} edge lines"
    cv.heading(
        fig,
        title,
        "The canonical function of the pentagon along the line y₂ = 5. The vertical axis is "
        "linear up to ±1 and logarithmic beyond.",
    )
    ax = cv.panel(fig, (0.95, 1.2, 7.1, 3.8))
    ax.axvspan(enter, leave, color=COBALT, alpha=0.08, linewidth=0)
    curve = fs.clip(values, limit)
    for x in shown.values():
        curve[np.abs(xs - x) < 0.02] = np.nan
    ax.plot(xs, curve, color=COBALT, linewidth=2.0)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    kinds = {edge: "edge" if enter - 0.1 < x < leave + 0.1 else "line" for edge, x in shown.items()}
    cv.vertical_marks(
        ax, [(x, f"{kinds[edge]} {fs.name(edge)}") for edge, x in shown.items()], stagger=0.07, font=8.5
    )
    ax.text(
        (enter + leave) / 2,
        0.06,
        "inside the pentagon",
        transform=ax.get_xaxis_transform(),
        fontsize=10,
        color=TEXT,
        ha="center",
    )
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(-limit, limit)
    ax.set_xlim(low, high)
    ax.set_xlabel("y₁ along the line")
    ax.set_ylabel("canonical function")
    small = cv.panel(fig, (8.65, 3.0, 2.7, 2.3))
    fs.outline(small, fill=COBALT, font=9)
    small.plot([-3.0, 15.0], [float(HEIGHT)] * 2, color=COBALT, linewidth=1.4, zorder=2)
    small.set_xlim(-3.4, 15.4)
    small.set_ylim(-1.8, 11.8)
    lines: Lines = (
        (f"positive on the whole inner stretch: {'yes' if positive_inside else 'no'}", TEXT, "normal"),
        (f"smallest value inside: {np.nanmin(values[inner]):.3f}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("The sign changes at every pole. Outside,", MUTED, "normal"),
        ("the function also vanishes where the line", MUTED, "normal"),
        ("meets the adjoint curve.", MUTED, "normal"),
    )
    cv.column(fig, 8.65, 2.55, lines)
    cv.note(fig, f"{CHART} The curve is cut where it leaves the frame; each dashed line is a pole.")
    return fig
