"""Private data and drawing helpers for the canonical form figures (one pentagon, one triangle)."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import Any

import numpy as np
import sympy
from matplotlib.axes import Axes
from matplotlib.patches import Polygon
from matplotlib.path import Path

from amplituhedron.core.types import Subset
from amplituhedron.forms.adjoint import adjoint_polynomial, edge_intersections
from amplituhedron.forms.polytope import canonical_function_symbolic
from amplituhedron.forms.residues import residue, residue_along
from amplituhedron.forms.simplex import chart_symbols, simplex_form, simplex_function_symbolic
from amplituhedron.tree.brackets import z_bracket
from amplituhedron.tree.cyclic_polytope import fan_triangulation
from amplituhedron.viz.gallery._amplituhedron_data import PENTAGON
from amplituhedron.viz.palette import COBALT, INK, MUTED, TEXT

__all__: list[str] = []

POINTS = np.array([[float(row[1]), float(row[2])] for row in PENTAGON])
EDGES: tuple[Subset, ...] = ((1, 2), (2, 3), (3, 4), (4, 5), (1, 5))
TRIANGLE = [[1, 0, 0], [1, 1, 0], [1, 0, 1]]
SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def clip(values: np.ndarray, limit: float) -> np.ndarray:
    """Hide the part of a curve beyond ``limit`` so that a pole is drawn as a gap, not as a spike."""
    out = np.array(values, dtype=float)
    out[np.abs(out) > limit] = np.nan
    return out


def name(labels: Subset) -> str:
    """Labels written as ``(1, 2, 3)``."""
    return "(" + ", ".join(str(label) for label in labels) + ")"


def pretty(expression: Any) -> str:
    """A small rational expression in typographic form: ``1/(y₁ (1 − y₁))``."""
    text = str(sympy.factor(expression))
    for symbol in chart_symbols(2):
        text = text.replace(str(symbol), str(symbol)[0] + str(symbol)[1:].translate(SUBSCRIPTS))
    return text.replace("**2", "²").replace("*", " ").replace("-", "−")


@lru_cache(maxsize=1)
def total() -> Any:
    """The canonical function of the pentagon as a numpy function of the chart coordinates."""
    return sympy.lambdify(chart_symbols(2), canonical_function_symbolic(PENTAGON), "numpy")


@lru_cache(maxsize=4)
def terms(ref: int) -> tuple[tuple[Subset, Any], ...]:
    """The triangles of the fan from ``ref``, each with its function as a numpy function."""
    symbols = chart_symbols(2)
    return tuple(
        (triangle, sympy.lambdify(symbols, simplex_function_symbolic(PENTAGON, triangle), "numpy"))
        for triangle in fan_triangulation(5, 2, ref)
    )


def inside(points: np.ndarray) -> np.ndarray:
    """Which of the given points of the plane lie inside the pentagon."""
    closed = Path(np.vstack([POINTS, POINTS[:1]]), closed=True)
    return np.asarray(closed.contains_points(points))


def heat_map(resolution: int) -> tuple[tuple[float, float, float, float], np.ndarray]:
    """Extent and values of the canonical function on a grid; points outside the pentagon are NaN."""
    low, high = POINTS.min(axis=0), POINTS.max(axis=0)
    xs = np.linspace(low[0], high[0], resolution)
    ys = np.linspace(low[1], high[1], resolution)
    X, Y = np.meshgrid(xs, ys)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.asarray(total()(X, Y), dtype=float)
    mask = inside(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    values[~mask | ~np.isfinite(values)] = np.nan
    return (float(low[0]), float(high[0]), float(low[1]), float(high[1])), values


def residual_points() -> list[tuple[tuple[Subset, Subset], tuple[float, float]]]:
    """The finite intersections of non-adjacent edge lines, each with the two edges that meet there."""
    found = []
    for point in edge_intersections(PENTAGON):
        if point[0] == 0:
            continue
        through = [
            edge for edge in EDGES if z_bracket([point, *PENTAGON], (1, edge[0] + 1, edge[1] + 1)) == 0
        ]
        found.append(((through[0], through[1]), (float(point[1] / point[0]), float(point[2] / point[0]))))
    return found


def adjoint_field(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Values of the adjoint polynomial of the pentagon on a grid."""
    poly = adjoint_polynomial(PENTAGON)
    evaluate = sympy.lambdify(list(poly.gens), poly.as_expr(), "numpy")
    X, Y = np.meshgrid(xs, ys)
    return np.asarray(evaluate(X, Y), dtype=float) * np.ones_like(X)


def edge_crossings(height: Fraction) -> dict[Subset, float]:
    """Where the horizontal line at ``height`` meets the line of each edge (parallel edges are left out)."""
    crossings: dict[Subset, float] = {}
    for a, b in EDGES:
        (_, xa, ya), (_, xb, yb) = PENTAGON[a - 1], PENTAGON[b - 1]
        if ya != yb:
            crossings[(a, b)] = float(xa + (height - ya) * (xb - xa) / (yb - ya))
    return crossings


def triangle_residues() -> list[dict[str, Any]]:
    """For each edge of the unit triangle: its residue form and the leading residues at its two ends."""
    y1, y2 = chart_symbols(2)
    form = simplex_form(TRIANGLE, (1, 2, 3))
    cases = (
        ((1, 2), residue(form, y2, 0), y1, ((1, 0), (2, 1))),
        ((1, 3), residue(form, y1, 0), y2, ((1, 0), (3, 1))),
        ((2, 3), residue_along(form, 1 - y1 - y2, y2), y1, ((3, 0), (2, 1))),
    )
    out = []
    for edge, on_edge, variable, ends in cases:
        (coefficient,) = on_edge.terms.values()
        leading = {vertex: residue(on_edge, variable, at).terms[()] for vertex, at in ends}
        top, bottom = sympy.fraction(sympy.factor(coefficient))
        sign = "−" if top == -1 else ""
        text = f"{sign}d{pretty(variable)} / ({pretty(bottom)})"
        out.append({"edge": edge, "form": text, "leading": leading})
    return out


def outline(ax: Axes, labels: bool = True, fill: str | None = None, font: float = 11.0) -> None:
    """The pentagon with its vertices and, optionally, their labels and a pale fill."""
    if fill is not None:
        ax.add_patch(Polygon(POINTS, closed=True, facecolor=fill, alpha=0.1, edgecolor="none"))
    ax.add_patch(Polygon(POINTS, closed=True, fill=False, edgecolor=INK, linewidth=1.6, zorder=3))
    ax.scatter(POINTS[:, 0], POINTS[:, 1], s=26, color=INK, zorder=4)
    if labels:
        middle = POINTS.mean(axis=0)
        for label, point in enumerate(POINTS, start=1):
            out = point + 1.0 * (point - middle) / np.linalg.norm(point - middle)
            ax.text(
                float(out[0]), float(out[1]), str(label), fontsize=font, color=TEXT, ha="center", va="center"
            )
    ax.set_aspect("equal")
    ax.axis("off")


def chords(ax: Axes, triangles: Any, colour: str = MUTED, style: Any = "-") -> None:
    """Draw the inner edges of a triangulation of the pentagon."""
    for triangle in triangles:
        for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[0], triangle[2])):
            if tuple(sorted((a, b))) not in EDGES:
                segment = POINTS[[a - 1, b - 1]]
                ax.plot(segment[:, 0], segment[:, 1], color=colour, linewidth=1.1, linestyle=style, zorder=2)


def draw_triangle(ax: Axes, structure: list[dict[str, Any]]) -> None:
    """The unit triangle with the residue form beside each edge and the leading residues at its ends."""
    corners = {1: np.array([0.0, 0.0]), 2: np.array([1.0, 0.0]), 3: np.array([0.0, 1.0])}
    shape = np.array(list(corners.values()))
    ax.add_patch(Polygon(shape, closed=True, facecolor=COBALT, alpha=0.08, edgecolor="none"))
    ax.add_patch(Polygon(shape, closed=True, fill=False, edgecolor=INK, linewidth=1.8))
    ax.scatter(shape[:, 0], shape[:, 1], s=40, color=INK, zorder=3)
    centre = shape.mean(axis=0)
    for vertex, corner in corners.items():
        out = corner + 0.085 * (corner - centre) / np.linalg.norm(corner - centre)
        ax.text(float(out[0]), float(out[1]), str(vertex), fontsize=12, color=TEXT, ha="center", va="center")
    turns = {(1, 2): 0, (1, 3): 90, (2, 3): -45}
    for case in structure:
        a, b = (corners[v] for v in case["edge"])
        normal = (a + b) / 2 - centre
        normal = normal / np.linalg.norm(normal)
        place = (a + b) / 2 + 0.13 * normal
        ax.text(
            float(place[0]),
            float(place[1]),
            case["form"],
            fontsize=10,
            color=TEXT,
            ha="center",
            va="center",
            rotation=turns[case["edge"]],
        )
        for vertex, value in case["leading"].items():
            corner = corners[vertex]
            other = b if vertex == case["edge"][0] else a
            spot = corner + 0.17 * (other - corner) / np.linalg.norm(other - corner) - 0.045 * normal
            sign = "+1" if value == 1 else "−1"
            ax.text(
                float(spot[0]),
                float(spot[1]),
                sign,
                fontsize=10.5,
                fontweight="bold",
                color=TEXT,
                ha="center",
            )
    ax.set_xlim(-0.32, 1.25)
    ax.set_ylim(-0.3, 1.17)
    ax.set_aspect("equal")
    ax.axis("off")
