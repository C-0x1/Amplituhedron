"""Private drawing helpers for plabic graphs in the gallery: a planar layout, faces, labels and trips.

The layout is a weighted barycentric (Tutte) embedding: the boundary vertices are fixed clockwise on the
unit circle, and every internal vertex sits at the weighted mean of its neighbours.  For the reduced
graphs drawn in the gallery this reproduces the rotation system of the graph without crossings.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch

from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.positroids.plabic_faces import faces
from amplituhedron.viz.palette import COBALT, HAIRLINE, INK, MUTED, PAPER, TEXT

__all__: list[str] = []

Point = tuple[float, float]
BOUNDARY_WEIGHT = 2.0  # pull of a boundary leg, relative to an internal edge
LEAF_RADIUS = 0.76  # distance of a lollipop from the centre of the disk
LINK_PULL = 0.62  # a vertex joined only to two boundary vertices is pulled towards the centre


def boundary_points(n: int) -> dict[Any, Point]:
    """The boundary vertices ``1, ..., n`` clockwise on the unit circle, starting at the top."""
    angles = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return {("b", i + 1): (float(np.cos(a)), float(np.sin(a))) for i, a in enumerate(angles)}


def _internal_edges(G: PlabicGraph) -> list[tuple[Any, Any]]:
    return [(a, b) for e, (a, b) in G.ends.items() if e not in G.cycle]


def layout(G: PlabicGraph) -> dict[Any, Point]:
    """Positions of all vertices: boundary on the circle, internal vertices at weighted barycentres."""
    pos = boundary_points(G.n)
    edges = _internal_edges(G)
    for v in G.color:
        if len(G.rot[v]) == 1:  # a lollipop hangs just inside its boundary vertex
            (x, y) = pos[G.other(G.rot[v][0], v)]
            pos[v] = (LEAF_RADIUS * x, LEAF_RADIUS * y)
    free = [v for v in G.color if v not in pos]
    if not free:
        return pos
    index = {v: t for t, v in enumerate(free)}
    matrix = np.zeros((len(free), len(free)))
    rhs = np.zeros((len(free), 2))
    for a, b in edges:
        for u, w in ((a, b), (b, a)):
            if u not in index:
                continue
            weight = BOUNDARY_WEIGHT if isinstance(w, tuple) else 1.0
            matrix[index[u], index[u]] += weight
            if w in index:
                matrix[index[u], index[w]] -= weight
            else:
                rhs[index[u]] += weight * np.array(pos[w])
    solution = np.linalg.solve(matrix, rhs)
    for v, t in index.items():
        only_boundary = all(isinstance(G.other(e, v), tuple) for e in G.rot[v])
        pull = LINK_PULL if only_boundary and len(G.rot[v]) == 2 else 1.0
        pos[v] = (pull * float(solution[t, 0]), pull * float(solution[t, 1]))
    return pos


def crossings(G: PlabicGraph, pos: dict[Any, Point]) -> int:
    """Number of pairs of edges without a common endpoint that cross in the drawing."""

    def side(p: Point, q: Point, r: Point) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    edges = _internal_edges(G)
    count = 0
    for s, (a, b) in enumerate(edges):
        for c, d in edges[s + 1 :]:
            if len({a, b, c, d}) < 4:
                continue
            first = side(pos[a], pos[b], pos[c]) * side(pos[a], pos[b], pos[d])
            second = side(pos[c], pos[d], pos[a]) * side(pos[c], pos[d], pos[b])
            count += first < 0 and second < 0
    return count


def matches_rotation_system(G: PlabicGraph, pos: dict[Any, Point]) -> bool:
    """Whether the edges at every internal vertex are drawn in the counter-clockwise order of ``rot``."""
    for v in G.color:
        ring = G.rot[v]
        if len(ring) < 3:
            continue
        angles = []
        for e in ring:
            x, y = pos[G.other(e, v)]
            angles.append(float(np.arctan2(y - pos[v][1], x - pos[v][0])))
        turns = [(angles[(t + 1) % len(ring)] - angles[t]) % (2 * np.pi) for t in range(len(ring))]
        if abs(sum(turns) - 2 * np.pi) > 1e-9:
            return False
    return True


def face_centres(G: PlabicGraph, pos: dict[Any, Point]) -> list[Point]:
    """One label position for every face, in the order of ``faces``; boundary faces lean to the circle."""
    centres = []
    for face in faces(G):
        corners = dict.fromkeys(d[1] for d in face if isinstance(d[1], tuple) or len(G.rot[d[1]]) > 1)
        points = [np.array(pos[v]) for v in corners]
        ends = [np.array(pos[d[1]]) + np.array(pos[d[2]]) for d in face if d[0] in G.cycle]
        for chord in ends:  # the middle of the boundary arc, counted twice
            arc = chord / np.linalg.norm(chord)
            points.extend([arc, arc])
        centre = np.mean(points, axis=0)
        centres.append((float(centre[0]), float(centre[1])))
    return centres


def draw(
    ax: Axes,
    G: PlabicGraph,
    pos: dict[Any, Point] | None = None,
    labels: list[str] | None = None,
    vertex_size: float = 90.0,
    font: float = 10.0,
    emphasised: tuple[int, ...] = (),
) -> dict[Any, Point]:
    """Draw the disk, the graph and (optionally) one text per face; returns the positions used.

    ``emphasised`` lists the indices of the face labels that are set in bold.
    """
    pos = layout(G) if pos is None else pos
    ax.add_patch(Circle((0, 0), 1.0, facecolor="#FFFFFF", edgecolor=HAIRLINE, linewidth=1.2, zorder=0))
    for a, b in _internal_edges(G):
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=MUTED, linewidth=1.3, zorder=1)
    for i in range(1, G.n + 1):
        x, y = pos[("b", i)]
        ax.scatter([x], [y], s=vertex_size * 0.3, color=MUTED, zorder=3)
        ax.text(1.15 * x, 1.15 * y, str(i), fontsize=font, color=TEXT, ha="center", va="center")
    for v, colour in G.color.items():
        ax.scatter(
            [pos[v][0]],
            [pos[v][1]],
            s=vertex_size,
            facecolors=PAPER if colour == "w" else INK,
            edgecolors=INK,
            linewidths=1.3,
            zorder=4,
        )
    if labels is not None:
        for index, ((x, y), label) in enumerate(zip(face_centres(G, pos), labels, strict=True)):
            weight = "bold" if index in emphasised else "normal"
            ax.text(
                x, y, label, fontsize=font, fontweight=weight, color=TEXT, ha="center", va="center", zorder=5
            )
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.28, 1.28)
    ax.set_aspect("equal")
    ax.axis("off")
    return pos


def draw_trip(ax: Axes, G: PlabicGraph, pos: dict[Any, Point], start: int, colour: str = COBALT) -> int:
    """Draw the trip from boundary vertex ``start`` over the graph; returns the label where it ends."""
    end, path = G.trip(start)
    points = [pos[path[0][1]], *(pos[dart[2]] for dart in path)]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    ax.plot(xs, ys, color=colour, linewidth=2.6, solid_capstyle="round", solid_joinstyle="round", zorder=2)
    for tail, head in zip(points[:-1], points[1:], strict=True):
        middle = ((tail[0] + head[0]) / 2, (tail[1] + head[1]) / 2)
        back = (middle[0] - 0.02 * (head[0] - tail[0]), middle[1] - 0.02 * (head[1] - tail[1]))
        ax.add_patch(
            FancyArrowPatch(
                back, middle, arrowstyle="-|>", mutation_scale=17, color=colour, linewidth=0, zorder=2.5
            )
        )
    return end


def name(label: tuple[int, ...]) -> str:
    """A face label such as ``(1, 3)`` written compactly as ``13``."""
    return "".join(str(member) for member in label)
