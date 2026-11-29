"""Gallery figures: integrals and cluster algebras (the box function, polylogarithms, quivers, flips)."""

from __future__ import annotations

import numpy as np
import sympy
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

from amplituhedron.cluster.exploration import expected_counts, is_finite_type
from amplituhedron.cluster.gr2n import flip, flip_is_plucker_relation, triangulations
from amplituhedron.cluster.rectangles import rectangle_label, rectangles_quiver
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.integrals.box import compare_box
from amplituhedron.integrals.landau import alpha_solution, cayley_matrix, is_physical, landau_report
from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _cluster_draw as cd
from amplituhedron.viz.palette import COBALT, INK, MUTED, TEXT, sequential_cmap

__all__ = ["associahedron", "box_function", "five_term", "landau", "pentagon", "quiver_gr36"]

Lines = tuple[tuple[str, str, str], ...]


@figure(
    "box_function",
    "The Davydychev-Usyukina box function",
    "The box function of two variables on a logarithmic grid, from its closed form in dilogarithms. At the "
    "marked point the closed form and a direct numerical integration agree to fifty digits. The blank "
    "band is where this closed form is not used.",
    "A heat map on logarithmic axes with a curved blank band from the upper left to the lower right.",
)
def box_function() -> Figure:
    """The Davydychev-Usyukina box function."""
    fig = cv.canvas()
    grid, values = cd.box_grid()
    check = compare_box(0.1, 0.2)
    digits = check.value["digits"]
    agreement = -int(sympy.floor(sympy.log(sympy.Float(str(check.value["difference"])), 10)))
    title = f"The box function Φ(x, y): closed form and integral agree to {min(agreement, digits)} digits"
    cv.heading(
        fig, title, "Values of the closed form on a logarithmic grid. The comparison is at the marked point."
    )
    ax = cv.panel(fig, (0.95, 1.1, 4.7, 4.2))
    image = ax.pcolormesh(grid, grid, np.ma.masked_invalid(values), shading="nearest", cmap=sequential_cmap())
    ax.scatter([0.1], [0.2], s=36, facecolors="#FFFFFF", edgecolors=INK, linewidths=1.3, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(False)
    ax.text(0.2, 0.86, "(1 − x − y)² ≤ 4xy", fontsize=9, color=TEXT, ha="center", va="center")
    bar = cv.panel(fig, (5.85, 1.6, 0.16, 3.2))
    scale = fig.colorbar(image, cax=bar)
    scale.set_label("Φ(x, y)", color=MUTED)
    scale.outline.set_visible(False)
    lines: Lines = (
        ("At (x, y) = (0.1, 0.2)", TEXT, "bold"),
        (f"closed form   {float(check.value['closed']):.12f}", TEXT, "normal"),
        (f"integral        {float(check.value['integral']):.12f}", TEXT, "normal"),
        (f"difference    {float(check.value['difference']):.1e}", TEXT, "normal"),
        (f"working precision: {digits} digits · status: {check.status.value}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Φ is the four-mass box integral, up to a", MUTED, "normal"),
        ("prefactor, as a function of two conformal", MUTED, "normal"),
        ("cross-ratios. It is symmetric in x and y.", MUTED, "normal"),
    )
    cv.column(fig, 7.15, 4.75, lines)
    cv.note(
        fig,
        "In the blank band the square root in the closed form is not real; the library does not evaluate "
        "the closed form there.",
    )
    return fig


@figure(
    "five_term",
    "The five-term identity at increasing precision",
    "The largest residual of the five-term identity of the Rogers dilogarithm over 25 points of the unit "
    "square, for working precisions from 15 to 120 digits. The residual stays at the size of the last "
    "digit carried, which is what an identity should show.",
    "Points falling along a straight dashed line on a logarithmic vertical axis.",
)
def five_term() -> Figure:
    """Five-term identity residual against working precision."""
    fig = cv.canvas()
    table = cd.five_term_table()
    digits = np.array(sorted(table))
    worst = np.array([max(table[d]) for d in digits])
    zeros = {d: sum(value == 0 for value in table[d]) for d in digits}
    within = bool((worst < 10.0 ** (1 - digits)).all())
    title = "The five-term identity holds to the last digit carried, from 15 to 120 digits"
    cv.heading(
        fig, title, "Largest residual over 25 points (x, y) of the unit square, at each working precision."
    )
    ax = cv.panel(fig, (0.95, 1.2, 6.6, 4.0))
    ax.plot(digits, 10.0 ** (-digits.astype(float)), color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.plot(digits, worst, color=COBALT, linewidth=1.4, marker="o", markersize=5)
    ax.set_yscale("log")
    ax.set_xlabel("working precision (decimal digits)")
    ax.set_ylabel("largest |residual|")
    ax.text(
        digits[3] + 2, 10.0 ** (-float(digits[3]) + 9), "guide: 10⁻ᵈ for d digits", fontsize=9.5, color=TEXT
    )
    rows: list[tuple[str, str, str]] = [("Points with residual exactly zero", TEXT, "bold")]
    rows.extend((f"{d} digits:   {zeros[d]} of {len(table[d])}", TEXT, "normal") for d in digits[::2])
    rows.extend(
        [
            ("", TEXT, "normal"),
            (f"always below ten units of the last digit: {'yes' if within else 'no'}", TEXT, "normal"),
            ("", TEXT, "normal"),
            ("A formula that is only approximately true", MUTED, "normal"),
            ("would level off instead of following the guide.", MUTED, "normal"),
        ]
    )
    cv.column(fig, 8.0, 4.85, tuple(rows))
    cv.note(
        fig,
        "L(x) + L(y) − L(xy) − L(x(1 − y)/(1 − xy)) − L(y(1 − x)/(1 − xy)) = 0 for the Rogers dilogarithm L. "
        "Status: numeric.",
    )
    return fig


@figure(
    "quiver_gr36",
    "The rectangles quiver of Gr(3, 6)",
    "The initial seed of the cluster algebra of the Grassmannian Gr(3, 6): ten Plucker coordinates labelled "
    "by rectangles, joined by the arrows of the quiver. Four vertices can be mutated and six are frozen.",
    "A three by three grid of labelled nodes and one extra node, joined by arrows; four nodes are round "
    "and six are square.",
)
def quiver_gr36() -> Figure:
    """The rectangles quiver of Gr(3,6)."""
    fig = cv.canvas()
    k, n = 3, 6
    quiver = rectangles_quiver(k, n)
    cells = [(0, 0)] + [(i, j) for i in range(1, k + 1) for j in range(1, n - k + 1)]
    place = {rectangle_label(i, j, k): (1.9 + 1.45 * j, 5.35 - 1.2 * i) for i, j in cells}
    frozen = {name for name, fixed in zip(quiver.names, quiver.frozen, strict=True) if fixed}
    mutable = [name for name in quiver.names if name not in frozen]
    arrows = quiver.arrows()
    title = f"The seed of Gr(3, 6): {len(quiver.names)} Plücker coordinates, {len(mutable)} of them mutable"
    cv.heading(
        fig, title, "The rectangles quiver. Round vertices can be mutated; square vertices are frozen."
    )
    ax = cv.inches(fig)
    for tail, head, _ in arrows:
        start, end = np.array(place[tail]), np.array(place[head])
        unit = (end - start) / np.linalg.norm(end - start)
        ax.add_patch(
            FancyArrowPatch(
                tuple(start + 0.36 * unit),
                tuple(end - 0.36 * unit),
                arrowstyle="-|>",
                mutation_scale=13,
                color=MUTED,
                linewidth=1.2,
            )
        )
    for name, (x, y) in place.items():
        fixed = name in frozen
        ax.scatter(
            [x],
            [y],
            s=1150,
            marker="s" if fixed else "o",
            facecolors="#FFFFFF",
            edgecolors=MUTED if fixed else COBALT,
            linewidths=1.2 if fixed else 2.2,
            zorder=3,
        )
        text = "".join(str(label) for label in name)
        ax.text(
            x,
            y,
            text,
            fontsize=10.5,
            fontweight="normal" if fixed else "bold",
            color=TEXT,
            ha="center",
            va="center",
            zorder=4,
        )
    count = expected_counts()[(k, n)]
    lines: Lines = (
        ("The seed", TEXT, "bold"),
        (f"{len(mutable)} mutable and {len(frozen)} frozen coordinates", TEXT, "normal"),
        (f"{len(arrows)} arrows", TEXT, "normal"),
        (f"{len(quiver.names)} = k (n − k) + 1 coordinates in every cluster", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("The cluster algebra", TEXT, "bold"),
        (f"finite type: {'yes' if is_finite_type(k, n) else 'no'}", TEXT, "normal"),
        (f"{count} clusters, all reached by mutation", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("A label lists the columns of a 3 × 3 minor.", MUTED, "normal"),
        ("Frozen coordinates are the cyclic minors", MUTED, "normal"),
        ("123, 234, …, 612; they are in every cluster.", MUTED, "normal"),
    )
    cv.column(fig, 7.6, 4.95, lines, step=0.33)
    cv.note(fig, "Arrows between two frozen vertices are omitted: they play no part in mutation.")
    return fig


@figure(
    "associahedron",
    "The exchange graph of Gr(2, 6)",
    "The fourteen clusters of the Grassmannian Gr(2, 6), drawn as the fourteen triangulations of a hexagon. "
    "Two clusters are joined when they differ by the flip of one diagonal. The graph is the skeleton of "
    "the three-dimensional associahedron, flattened onto the page.",
    "A planar graph whose fourteen nodes are small hexagons, each cut into triangles by three diagonals.",
)
def associahedron() -> Figure:
    """The exchange graph of Gr(2,6): the associahedron with 14 vertices."""
    fig = cv.canvas()
    graph, pos = cd.schlegel(6)
    lengths = sorted(len(cycle) for cycle in cd.faces(graph))
    title = (
        f"{graph.number_of_nodes()} triangulations, {graph.number_of_edges()} flips: "
        "the exchange graph of Gr(2, 6) is an associahedron"
    )
    cv.heading(
        fig, title, "Each node is a cluster: a hexagon with three diagonals. An edge flips one diagonal."
    )
    ax = cv.inches(fig)
    centre, radius = np.array([3.75, 2.92]), 2.2
    spots = {node: tuple(centre + radius * np.array(point)) for node, point in pos.items()}
    for a, b in graph.edges():
        ax.plot([spots[a][0], spots[b][0]], [spots[a][1], spots[b][1]], color=MUTED, linewidth=1.1, zorder=1)
    for node, spot in spots.items():
        cd.polygon_glyph(ax, spot, 0.27, 6, node)
    squares, pentagons = lengths.count(4), lengths.count(5)
    lines: Lines = (
        ("The polytope", TEXT, "bold"),
        (f"{graph.number_of_nodes()} vertices, {graph.number_of_edges()} edges", TEXT, "normal"),
        (f"{squares} square faces, {pentagons} pentagonal faces", TEXT, "normal"),
        ("every vertex has degree 3", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("A square face: two flips that do not interact.", MUTED, "normal"),
        ("A pentagonal face: one diagonal stays and cuts", MUTED, "normal"),
        ("off a triangle; the rest is the pentagon of Gr(2, 5).", MUTED, "normal"),
        ("The region outside is one of the pentagonal faces.", MUTED, "normal"),
    )
    cv.column(fig, 7.75, 4.75, lines)
    cv.projection_note(fig, "a planar drawing of the edge graph of a three-dimensional polytope")
    return fig


@figure(
    "pentagon",
    "The exchange pentagon of Gr(2, 5)",
    "The five clusters of the Grassmannian Gr(2, 5), drawn as the five triangulations of a pentagon and "
    "joined in a cycle by flips. Each flip exchanges one Plucker coordinate for another through a "
    "three-term Plucker relation.",
    "Five pentagons, each with two diagonals, arranged in a ring and joined by five labelled lines.",
)
def pentagon() -> Figure:
    """The A2 exchange pentagon as triangulations."""
    fig = cv.canvas()
    C = sample_positive(2, 5, "bridge", seed=1).matrix
    clusters = triangulations(5)
    order = [clusters[0]]
    while len(order) < len(clusters):
        order.append(next(t for d in sorted(order[-1]) if (t := flip(order[-1], d, 5)) not in order))
    checks = [flip_is_plucker_relation(cluster, d, C) for cluster in clusters for d in sorted(cluster)]
    count = len(clusters)
    title = f"{count} triangulations and {count} flips: the exchange graph of Gr(2, 5) is a pentagon"
    cv.heading(fig, title, "A flip trades one diagonal for the other diagonal of the same quadrilateral.")
    ax = cv.inches(fig)
    ring = np.array([3.6, 2.95]) + 1.85 * cd.corners(len(order))
    for index, cluster in enumerate(order):
        following = order[(index + 1) % len(order)]
        a, b = ring[index], ring[(index + 1) % len(order)]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=MUTED, linewidth=1.2, zorder=1)
        (old,), (new,) = sorted(cluster - following), sorted(following - cluster)
        middle = (a + b) / 2
        out = middle + 0.42 * (middle - np.array([3.6, 2.95])) / np.linalg.norm(
            middle - np.array([3.6, 2.95])
        )
        label = f"p{old[0]}{old[1]} ↔ p{new[0]}{new[1]}"
        ax.text(float(out[0]), float(out[1]), label, fontsize=9, color=TEXT, ha="center", va="center")
        cd.polygon_glyph(ax, (float(a[0]), float(a[1])), 0.5, 5, cluster, labels=True)
    diagonals = sorted({d for cluster in clusters for d in cluster})
    lines: Lines = (
        ("Cluster variables", TEXT, "bold"),
        (f"{len(diagonals)} diagonals: " + ", ".join(f"p{a}{b}" for a, b in diagonals), TEXT, "normal"),
        ("5 sides, frozen: p12, p23, p34, p45, p15", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Exchange relations", TEXT, "bold"),
        (f"{sum(checks)} of {len(checks)} flips, each edge both ways, are", TEXT, "normal"),
        ("three-term Plücker relations (exact)", TEXT, "normal"),
        ("for example  p13 p24 = p12 p34 + p14 p23", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Going round the pentagon returns to the start", MUTED, "normal"),
        ("after five mutations: the cluster algebra of type A₂.", MUTED, "normal"),
    )
    cv.column(fig, 6.95, 4.85, lines)
    cv.note(fig, "The relations are checked on the minors of a sampled totally positive 2 × 5 matrix.")
    return fig


@figure(
    "landau",
    "Landau polynomial of the bubble",
    "The leading Landau polynomial of the one-loop bubble with masses 1 and 2 as a function of the squared "
    "momentum s. It vanishes at s = 1 and s = 9. Only at s = 9, the normal threshold, are both Feynman "
    "parameters positive.",
    "A downward parabola crossing zero at two marked points, one hollow and one filled.",
)
def landau() -> Figure:
    """Landau polynomial of the bubble with its two thresholds."""
    fig = cv.canvas()
    report = landau_report("bubble")
    symbols = {str(symbol): symbol for symbol in report.value["polynomial"].free_symbols}
    s = symbols["s"]
    polynomial = sympy.expand(report.value["polynomial"].subs({symbols["m1"]: 1, symbols["m2"]: 2}))
    roots = sorted(sympy.solve(polynomial, s))
    physical = {root: is_physical(alpha_solution(cayley_matrix([1, 4], {(1, 2): root}))) for root in roots}
    good = [root for root in roots if physical[root]]
    zeros = f"s = {roots[0]} and s = {roots[1]}"
    title = f"The bubble is singular at {zeros}; only s = {good[0]} is a physical threshold"
    cv.heading(fig, title, "Leading Landau polynomial of the bubble with masses m₁ = 1 and m₂ = 2.")
    ax = cv.panel(fig, (0.95, 1.2, 6.6, 4.0))
    xs = np.linspace(-1.5, 11.5, 400)
    ax.plot(xs, sympy.lambdify(s, polynomial, "numpy")(xs), color=COBALT, linewidth=2.0)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    names = {True: "normal threshold\n(m₁ + m₂)²", False: "pseudo-threshold\n(m₁ − m₂)²"}
    for root in roots:
        face = COBALT if physical[root] else "#FFFFFF"
        ax.scatter([float(root)], [0.0], s=70, facecolors=face, edgecolors=COBALT, linewidths=1.8, zorder=4)
        side, shift = ("left", 0.3) if root == roots[0] else ("right", -0.3)
        label = f"s = {root}\n{names[physical[root]]}"
        ax.text(float(root) + shift, -0.45, label, fontsize=9.5, color=TEXT, ha=side, va="top")
    ax.set_xlabel("s")
    ax.set_ylabel("Landau polynomial")
    ax.set_ylim(-4.6, 5.2)
    rows: list[tuple[str, str, str]] = [("Feynman parameters at each zero", TEXT, "bold")]
    for root in roots:
        alphas = alpha_solution(cayley_matrix([1, 4], {(1, 2): root}))
        verdict = "both positive" if physical[root] else "one negative"
        values = f"({alphas[0]}, {alphas[1]})".replace("-", "−")
        rows.append((f"s = {root}:   α = {values}, {verdict}", TEXT, "normal"))
    rows.extend(
        [
            ("", TEXT, "normal"),
            (f"polynomial: {sympy.factor(polynomial)}".replace("*", " ").replace("-", "−"), TEXT, "normal"),
            (f"status: {report.status.value}", TEXT, "normal"),
            ("", TEXT, "normal"),
            ("The Landau equations ask for a null vector of", MUTED, "normal"),
            ("the Cayley matrix. A singularity lies on the", MUTED, "normal"),
            ("physical sheet when its entries are positive.", MUTED, "normal"),
        ]
    )
    cv.column(fig, 8.0, 4.85, tuple(rows))
    cv.note(
        fig, "Filled marker: positive Feynman parameters. Hollow marker: a zero with a negative parameter."
    )
    return fig
