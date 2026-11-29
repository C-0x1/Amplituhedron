"""Gallery figures: the amplituhedron (a polygon, a cyclic polytope, sign flips, clouds, limits, cells)."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from amplituhedron.tree.cyclic_polytope import f_vector, gale_facets
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.projections import apply, coordinate_projection, pca_projection
from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _amplituhedron_data as data
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.palette import (
    CATEGORICAL_LIGHT,
    COBALT,
    HAIRLINE,
    INK,
    MUTED,
    PAPER,
    SEQUENTIAL,
    TEXT,
    VERMILION,
)

__all__ = [
    "cloud_projection",
    "cyclic_polytope",
    "degeneration",
    "kermit_coverage",
    "polygon_fan",
    "sign_flips",
]

Lines = tuple[tuple[str, str, str], ...]


def _name(labels: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(label) for label in labels) + ")"


@figure(
    "polygon_fan",
    "The k = 1, m = 2 amplituhedron is a polygon",
    "The amplituhedron for k = 1 and m = 2 with five points is a convex pentagon. A fan of three triangles "
    "from vertex 1 tiles it; the exact areas of the triangles add up to the area of the pentagon, and a "
    "fan from another vertex gives the same total.",
    "A pentagon with numbered corners, cut into three shaded triangles by two diagonals from corner 1.",
)
def polygon_fan() -> Figure:
    """The k = 1, m = 2 amplituhedron: a pentagon with a fan triangulation."""
    fig = cv.canvas()
    fan = data.fan_areas(1)
    other = data.fan_areas(3)
    title = f"A pentagon is a k = 1, m = 2 amplituhedron: {len(fan)} triangles tile it"
    cv.heading(fig, title, "The fan from vertex 1. Each triangle is labelled with its vertices and its area.")
    points = np.array([[float(row[1]), float(row[2])] for row in data.PENTAGON])
    ax = cv.panel(fig, (0.9, 0.85, 5.3, 4.55))
    for (triangle, area), tint in zip(fan, SEQUENTIAL[:3], strict=True):
        corners = points[[label - 1 for label in triangle]]
        ax.add_patch(Polygon(corners, closed=True, facecolor=tint, alpha=0.22, edgecolor="none"))
        ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=MUTED, linewidth=1.0))
        x, y = (float(value) for value in corners.mean(axis=0))
        ax.text(x, y, f"{_name(triangle)}\narea {area}", fontsize=10, color=TEXT, ha="center", va="center")
    ax.add_patch(Polygon(points, closed=True, fill=False, edgecolor=INK, linewidth=1.8))
    middle = points.mean(axis=0)
    ax.scatter(points[:, 0], points[:, 1], s=42, color=INK, zorder=3)
    for label, point in enumerate(points, start=1):
        out = point + 0.9 * (point - middle) / np.linalg.norm(point - middle)
        ax.text(float(out[0]), float(out[1]), str(label), fontsize=12, color=TEXT, ha="center", va="center")
    ax.set_xlim(-1.6, 13.6)
    ax.set_ylim(-1.4, 11.4)
    ax.set_aspect("equal")
    ax.axis("off")
    total, check = sum(area for _, area in fan), sum(area for _, area in other)
    lines: Lines = (
        ("The fan from vertex 1", TEXT, "bold"),
        (" + ".join(str(area) for _, area in fan) + f" = {total}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("The fan from vertex 3", TEXT, "bold"),
        (", ".join(_name(triangle) for triangle, _ in other), TEXT, "normal"),
        (" + ".join(str(area) for _, area in other) + f" = {check}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Every point of the pentagon is a combination", MUTED, "normal"),
        ("c₁Z₁ + … + c₅Z₅ with no negative coefficient.", MUTED, "normal"),
        ("Its triangulations differ; the total does not.", MUTED, "normal"),
    )
    cv.column(fig, 6.9, 4.75, lines)
    cv.note(
        fig,
        "Chart: the row (1, x, y) of Z is drawn at the point (x, y). An area is half of the bracket of its "
        "three vertices, an exact rational number.",
    )
    return fig


@figure(
    "cyclic_polytope",
    "A cyclic polytope in three dimensions",
    "The k = 1, m = 3 amplituhedron with six points is a cyclic polytope: the convex hull of six points on "
    "the moment curve. It has 12 edges and 8 triangular facets, given by Gale's evenness condition.",
    "A three-dimensional solid with six numbered corners on a curve and eight translucent triangular faces.",
)
def cyclic_polytope() -> Figure:
    """A cyclic polytope (k = 1, m = 3) in three dimensions."""
    fig = cv.canvas()
    n = 6
    ts = [Fraction(j, 4) for j in (-5, -3, -1, 1, 3, 5)]
    Z = moment_curve_data(ts, 4)
    points = np.array([[float(row[1]), float(row[2]), float(row[3] - row[1])] for row in Z])
    facets = gale_facets(n, 3)
    counts = f_vector(n, 3)
    title = f"{n} points on the moment curve span a cyclic polytope with {len(facets)} facets"
    cv.heading(
        fig,
        title,
        "k = 1, m = 3, drawn in the coordinates (t, t², t³ − t): a change of basis of determinant 1.",
    )
    ax: Any = cv.panel(fig, (0.5, 0.55, 5.9, 5.1), projection="3d")
    triangles = [points[[label - 1 for label in facet]] for facet in facets]
    ax.add_collection3d(
        Poly3DCollection(triangles, facecolor=COBALT, edgecolor=INK, linewidths=0.9, alpha=0.14)
    )
    curve = np.linspace(float(ts[0]), float(ts[-1]), 120)
    ax.plot(curve, curve**2, curve**3 - curve, color=COBALT, linewidth=1.6)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=34, color=INK, depthshade=False)
    centre = points.mean(axis=0)
    spread = points.max(axis=0) - points.min(axis=0)
    for label, point in enumerate(points, start=1):
        out = point + 0.07 * spread * np.sign(point - centre)
        ax.text(out[0], out[1], out[2], str(label), fontsize=11, color=TEXT, ha="center", va="center")
    ax.set_xlabel("t", color=MUTED)
    ax.set_ylabel("t²", color=MUTED)
    ax.set_zlabel("t³ − t", color=MUTED)
    ax.view_init(elev=22, azim=-72)
    ax.set_box_aspect((1.3, 1.0, 1.0))
    ax.locator_params(nbins=4)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PAPER)
        axis.pane.set_edgecolor(HAIRLINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    first = [facet for facet in facets if 1 in facet and n not in facet]
    last = [facet for facet in facets if n in facet and 1 not in facet]
    both = [facet for facet in facets if 1 in facet and n in facet]
    lines: Lines = (
        ("Faces by dimension", TEXT, "bold"),
        (f"{counts[0]} vertices, {counts[1]} edges, {counts[2]} facets", TEXT, "normal"),
        (f"Euler characteristic {counts[0] - counts[1] + counts[2]}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Facets through vertex 1", TEXT, "bold"),
        (",  ".join(_name(facet) for facet in first), TEXT, "normal"),
        (f"Facets through vertex {n}", TEXT, "bold"),
        (",  ".join(_name(facet) for facet in last), TEXT, "normal"),
        ("Through both", TEXT, "bold"),
        (",  ".join(_name(facet) for facet in both), TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Gale's evenness condition lists the facets", MUTED, "normal"),
        ("without computing a convex hull.", MUTED, "normal"),
    )
    cv.column(fig, 7.0, 5.0, lines, step=0.33)
    cv.projection_note(fig, "a three-dimensional solid drawn on the page, seen from one direction")
    return fig


@figure(
    "sign_flips",
    "Sign flips decide membership for m = 2",
    "The sequence of brackets of Y with 1 and i, for i from 2 to 6, for a point inside the amplituhedron "
    "with n = 6, k = 2, m = 2 and for a point outside it. Inside, the sequence changes sign exactly twice; "
    "outside it changes sign once.",
    "Two bar charts with five signed bars each; the left one changes sign twice and the right one once.",
)
def sign_flips() -> Figure:
    """Sign-flip sequence of an interior point and of an exterior point."""
    fig = cv.canvas()
    cases = data.flip_cases()
    counts = [report.value["var"] for _, report in cases]
    required = cases[0][1].value["required_flips"]
    title = (
        f"{counts[0]} sign flips inside, {counts[1]} outside: the sequence ⟨Y 1 i⟩ decides for k = {required}"
    )
    cv.heading(
        fig,
        title,
        "n = 6, k = 2, m = 2. Bars are the exact brackets ⟨Y 1 i⟩; a dashed line marks each change of sign.",
    )
    for (_, report), left in zip(cases, (0.95, 6.75), strict=True):
        values = [float(value) for value in report.value["flip_sequence"]]
        ax = cv.panel(fig, (left, 1.55, 4.6, 3.5))
        colours = [COBALT if value > 0 else VERMILION for value in values]
        positions = list(range(2, 2 + len(values)))
        ax.bar(positions, values, width=0.5, color=colours, linewidth=0)
        ax.axhline(0, color=MUTED, linewidth=0.9)
        reach = max(abs(value) for value in values)
        for position, value in zip(positions, values, strict=True):
            sign = "+" if value > 0 else "−" if value < 0 else "0"
            offset = 0.07 * reach * (1 if value >= 0 else -1)
            ax.text(position, value + offset, sign, fontsize=12, color=TEXT, ha="center", va="center")
        nonzero = [(p, v) for p, v in zip(positions, values, strict=True) if v != 0]
        for (p0, v0), (_, v1) in zip(nonzero[:-1], nonzero[1:], strict=True):
            if v0 * v1 < 0:
                ax.axvline(p0 + 0.5, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.set_ylim(-1.25 * reach, 1.25 * reach)
        ax.set_xticks(positions)
        ax.set_xlabel("i")
        ax.grid(axis="x", visible=False)
        inside = report.value["inside"]
        verdict = "inside the amplituhedron" if inside else "outside the amplituhedron"
        ax.set_title(f"A point {verdict}", loc="left", fontsize=11, fontweight="bold", color=TEXT)
        text = cv.inches(fig)
        relation = "=" if report.value["var"] == required else "≠"
        text.text(
            left,
            0.95,
            f"sign flips: {report.value['var']} {relation} k = {required} · status: {report.status.value}",
            fontsize=10,
            color=TEXT,
            va="center",
        )
    cv.note(
        fig,
        "The full test also asks the boundary brackets ⟨Y i i+1⟩ to share one sign; the outside point "
        "fails that as well. Blue bars are positive, red bars negative.",
    )
    return fig


@figure(
    "cloud_projection",
    "Two projections of a point cloud of the amplituhedron",
    "Six hundred sampled points of the four-dimensional amplituhedron with n = 6, k = 2, m = 2, shown in "
    "two different two-dimensional projections. Both pictures are shadows: they can hide holes and make "
    "distant points overlap.",
    "Two scatter plots of the same six hundred points with different shapes.",
)
def cloud_projection() -> Figure:
    """Projected point cloud of A(6, 2, 2) with its disclaimer."""
    fig = cv.canvas()
    coords = data.cloud()["coords"]
    principal = pca_projection(coords, 2)
    chart = coordinate_projection(coords.shape[1], (0, 1))
    kept = round(100 * float(principal.explained_variance or 0.0))
    title = f"Two shadows of one amplituhedron: {len(coords)} points of A(6, 2, 2)"
    cv.heading(
        fig,
        title,
        f"The object has dimension {coords.shape[1]}. Left: two principal components ({kept}% of the "
        "variance). Right: two chart coordinates.",
    )
    panels = (
        (principal, 0.95, "principal component 1", "principal component 2"),
        (chart, 6.75, "chart coordinate 1", "chart coordinate 2"),
    )
    for projection, left, xlabel, ylabel in panels:
        ax = cv.panel(fig, (left, 1.5, 4.6, 3.75))
        shadow = apply(projection, coords)
        ax.scatter(shadow[:, 0], shadow[:, 1], s=9, color=COBALT, alpha=0.55, edgecolors="none")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    cv.projection_note(
        fig,
        "chart coordinates of Y in Gr(2, 4), projected linearly to the plane. The sampling is not uniform: "
        "density is not volume",
    )
    return fig


@figure(
    "degeneration",
    "Boundary brackets along a collinear limit",
    "The five boundary brackets of a fixed point of the amplituhedron with n = 5, k = 2, m = 2 while the "
    "external point 3 slides onto point 2. Only the bracket of Y with 2 and 3 tends to zero, in proportion "
    "to the parameter t; the other four stay finite.",
    "A plot with logarithmic axes: one straight line falling to the lower left and four nearly level lines.",
)
def degeneration() -> Figure:
    """Boundary brackets along a collinear degeneration."""
    fig = cv.canvas()
    ts, report = data.collinear_family()
    brackets = report.value["brackets"]
    orders = report.value["orders"]
    vanishing = [labels for labels, order in orders.items() if order]
    name = " ".join(str(label) for label in vanishing[0])
    title = f"When Z₃ slides onto Z₂, only ⟨Y {name}⟩ vanishes, and it does so linearly in t"
    cv.heading(
        fig,
        title,
        "n = 5, k = 2, m = 2, with C fixed and Z₃(t) = Z₂ + t (Z₃ − Z₂). Both axes are logarithmic.",
    )
    ax = cv.panel(fig, (0.95, 1.2, 7.2, 4.0))
    xs = [float(t) for t in ts]
    for labels, values in brackets.items():
        ys = [abs(float(value)) for value in values]
        main = labels in vanishing
        colour, width = (COBALT, 2.0) if main else (MUTED, 1.2)
        ax.plot(xs, ys, color=colour, linewidth=width, zorder=3 if main else 2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("t  (the limit is to the right)")
    ax.set_ylabel("absolute value of the bracket")
    low = abs(float(brackets[vanishing[0]][-1]))
    anchor = abs(float(brackets[vanishing[0]][-6]))
    ax.text(xs[-6], anchor * 3.2, f"⟨Y {name}⟩ ∝ t", fontsize=10.5, color=TEXT, ha="left", va="center")
    ax.text(xs[-1] * 1.5, 420, "the other four brackets", fontsize=10.5, color=TEXT, ha="right", va="center")
    ax.set_ylim(low / 3, 1500)
    positive = report.value["positive_along_family"]
    rows: list[tuple[str, str, str]] = [("Vanishing order as t → 0", TEXT, "bold")]
    for labels, order in orders.items():
        rows.append((f"⟨Y {' '.join(str(label) for label in labels)}⟩:   order {order}", TEXT, "normal"))
    rows.extend(
        [
            ("", TEXT, "normal"),
            (f"data positive along the family: {'yes' if positive else 'no'}", TEXT, "normal"),
            (f"status of the orders: {report.status.value}", TEXT, "normal"),
            ("", TEXT, "normal"),
            ("The values are exact rationals; the orders", MUTED, "normal"),
            ("are slopes read off at the two smallest t.", MUTED, "normal"),
        ]
    )
    cv.column(fig, 8.65, 4.85, tuple(rows))
    cv.note(
        fig,
        "For k = 2 the bracket ⟨Y 5 1⟩ is negative inside (the twisted sign); its size is shown.",
    )
    return fig


@figure(
    "kermit_coverage",
    "Sampled points coloured by kermit cell",
    "Six hundred sampled points of the amplituhedron with n = 6, k = 2, m = 2, each coloured by the kermit "
    "cell that contains it. Every point lies in exactly one of the six cells, as a triangulation requires; "
    "in the projection the cells overlap.",
    "A scatter plot in six colours with a label on each group, beside a bar chart of six counts.",
)
def kermit_coverage() -> Figure:
    """Sampled points of A(6, 2, 2) coloured by kermit cell (with direct labels)."""
    fig = cv.canvas()
    cloud = data.cloud()
    coords, cells, located = cloud["coords"], cloud["cells"], cloud["located"]
    single = sum(len(found) == 1 for found in located)
    shadow = apply(pca_projection(coords, 2), coords)
    title = f"{single} of {len(located)} sampled points lie in exactly one of the {len(cells)} kermit cells"
    cv.heading(
        fig, title, "A(6, 2, 2), two principal components. Each colour is one cell of the triangulation."
    )
    ax = cv.panel(fig, (0.95, 1.4, 6.2, 3.9))
    bars = cv.panel(fig, (8.35, 1.4, 2.9, 3.9))
    counts, anchors = [], []
    for index, cell in enumerate(cells):
        mask = np.array([found == [cell] for found in located])
        colour = CATEGORICAL_LIGHT[index]
        ax.scatter(shadow[mask, 0], shadow[mask, 1], s=11, color=colour, alpha=0.75, edgecolors="none")
        counts.append(int(mask.sum()))
        anchors.append(np.median(shadow[mask], axis=0) if counts[-1] else np.array([np.nan, np.nan]))
    for index, (x, y) in enumerate(cv.spread(anchors)):
        if counts[index]:
            box = {
                "boxstyle": "round,pad=0.22",
                "facecolor": "#FFFFFF",
                "edgecolor": CATEGORICAL_LIGHT[index],
            }
            ax.text(
                x, y, _name(cells[index]), fontsize=10, fontweight="bold", color=TEXT, ha="center", bbox=box
            )
    ax.set_xlabel("principal component 1")
    ax.set_ylabel("principal component 2")
    rows = list(range(len(cells)))[::-1]
    bars.barh(rows, counts, height=0.5, color=CATEGORICAL_LIGHT[: len(cells)], linewidth=0)
    for row, count in zip(rows, counts, strict=True):
        bars.text(count + max(counts) * 0.03, row, str(count), fontsize=9.5, color=TEXT, va="center")
    bars.set_yticks(rows)
    bars.set_yticklabels([_name(cell) for cell in cells])
    bars.set_xlim(0, max(counts) * 1.18)
    bars.set_xlabel("sampled points in the cell")
    bars.grid(axis="y", visible=False)
    cv.projection_note(
        fig,
        "chart coordinates of Y in Gr(2, 4), projected to their two principal components. Cells that "
        "overlap here have disjoint interiors in four dimensions",
    )
    return fig
