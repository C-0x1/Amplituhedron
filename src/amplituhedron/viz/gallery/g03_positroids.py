"""Gallery figures: positroids (cell counts, the closure poset, Le-diagrams, chords, necklaces, bridges)."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.bridges import bridge_decomposition, bridge_matrix_symbolic
from amplituhedron.positroids.enumeration import enumerate_cells, f_vector
from amplituhedron.positroids.le_network import le_of_affine
from amplituhedron.positroids.necklace import necklace_from_affine
from amplituhedron.positroids.poset import closure_poset, diamond_property, is_eulerian
from amplituhedron.viz.diagrams import plot_bridge_ladder, plot_chord_diagram
from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.palette import COBALT, FOAM, HAIRLINE, INK, MUTED, TEXT
from amplituhedron.viz.posets import plot_hasse

__all__ = ["bridge_ladder", "cell_counts", "chord_diagrams", "hasse_gr24", "le_diagrams", "necklace"]


def _side_text(
    fig: Figure, x: float, top: float, lines: tuple[tuple[str, str, str], ...], step: float = 0.33
) -> None:
    """A column of short lines (text, colour, weight) starting at ``(x, top)``, in inches."""
    ax = cv.inches(fig)
    for row, (line, colour, weight) in enumerate(lines):
        ax.text(x, top - step * row, line, fontsize=10.5, color=colour, fontweight=weight, va="center")


@figure(
    "cell_counts",
    "Cells of three positive Grassmannians by dimension",
    "The f-vectors of the positive Grassmannians Gr(2, 4), Gr(2, 5) and Gr(3, 6): the number of positroid "
    "cells of each dimension. Each has a single top cell, and its alternating sum is 1.",
    "Three bar charts of cell counts against dimension, each bar labelled with its count.",
)
def cell_counts() -> Figure:
    """f-vectors of Gr(2, 4), Gr(2, 5) and Gr(3, 6)."""
    fig = cv.canvas()
    cases = ((2, 4), (2, 5), (3, 6))
    vectors = {case: f_vector(*case) for case in cases}
    totals = [sum(vector) for vector in vectors.values()]
    title = f"{totals[0]}, {totals[1]} and {totals[2]} cells: three positive Grassmannians by dimension"
    cv.heading(
        fig, title, "Number of positroid cells of each dimension. Every f-vector ends in a single top cell."
    )
    lefts, widths = (0.95, 3.9, 7.4), (2.3, 2.9, 4.0)
    for (k, n), left, width in zip(cases, lefts, widths, strict=True):
        vector = vectors[(k, n)]
        ax = cv.panel(fig, (left, 1.15, width, 3.95))
        ax.bar(range(len(vector)), vector, width=0.5, color=COBALT, linewidth=0)
        for dimension, count in enumerate(vector):
            ax.text(
                dimension,
                count + max(vector) * 0.015,
                str(count),
                ha="center",
                va="bottom",
                fontsize=9,
                color=TEXT,
            )
        ax.set_xticks(range(len(vector)))
        ax.set_xlabel("dimension of the cell")
        ax.set_ylim(0, max(vector) * 1.1)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        euler = sum((-1) ** d * count for d, count in enumerate(vector))
        ax.set_title(
            f"Gr({k}, {n}) · {sum(vector)} cells · χ = {euler}", loc="left", fontsize=10.5, color=TEXT
        )
        if left == lefts[0]:
            ax.set_ylabel("number of cells")
    cv.note(
        fig, "χ is the alternating sum of the f-vector. It is 1: the positive Grassmannian is a closed ball."
    )
    return fig


@figure(
    "hasse_gr24",
    "The closure poset of Gr(2, 4)",
    "The 33 positroid cells of the positive Grassmannian Gr(2, 4), in rows by dimension, with a line for "
    "each codimension-one boundary. The poset is Eulerian.",
    "A Hasse diagram with five rows of dots joined by lines, one dot at the top and six at the bottom.",
)
def hasse_gr24() -> Figure:
    """Hasse diagram of the 33 cells of Gr(2, 4)."""
    fig = cv.canvas()
    poset = closure_poset(2, 4)
    top = enumerate_cells(2, 4)[0]
    title = f"The {poset.number_of_nodes()} cells of Gr(2, 4) form an Eulerian poset"
    cv.heading(
        fig, title, "Rows are dimensions; a line joins a cell to each of its codimension-one boundaries."
    )
    ax = cv.panel(fig, (0.95, 0.75, 7.1, 4.7))
    plot_hasse(poset, highlight=[top], ax=ax)
    ax.grid(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_visible(False)
    ax.tick_params(length=0, colors=TEXT)
    vector = f_vector(2, 4)
    lines = (
        ("What the diagram holds", TEXT, "bold"),
        (f"{poset.number_of_nodes()} cells, {poset.number_of_edges()} cover relations", TEXT, "normal"),
        (f"cells by dimension: {', '.join(str(count) for count in vector)}", TEXT, "normal"),
        ("", TEXT, "normal"),
        (f"Eulerian: {'yes' if is_eulerian(poset) else 'no'}", TEXT, "normal"),
        (
            f"every interval of length 2 is a diamond: {'yes' if diamond_property(poset) else 'no'}",
            TEXT,
            "normal",
        ),
        ("", TEXT, "normal"),
        ("The marked dot is the top cell,", MUTED, "normal"),
        ("where all six minors are positive.", MUTED, "normal"),
    )
    _side_text(fig, 8.45, 4.8, lines)
    cv.note(fig, "Both properties are computed from the poset when the figure is rendered.")
    return fig


def _le_boxes(ax: Any, x: float, y: float, diagram: Any, size: float) -> None:
    """One Le-diagram with its top-left corner at ``(x, y)``: filled boxes hold 1, empty boxes 0."""
    k, width = diagram.k, diagram.n - diagram.k
    ax.add_patch(
        Rectangle((x, y - k * size), width * size, k * size, fill=False, edgecolor=HAIRLINE, linewidth=0.8)
    )
    for row, entries in enumerate(diagram.fill):
        for column, entry in enumerate(entries):
            corner = (x + column * size, y - (row + 1) * size)
            face = COBALT if entry else "#FFFFFF"
            ax.add_patch(Rectangle(corner, size, size, facecolor=face, edgecolor=INK, linewidth=0.9))
            centre = (corner[0] + size / 2, corner[1] + size / 2)
            ax.text(
                *centre,
                "1" if entry else "0",
                fontsize=8.5,
                color=FOAM if entry else TEXT,
                ha="center",
                va="center",
            )


@figure(
    "le_diagrams",
    "All Le-diagrams of Gr(2, 4)",
    "The 33 Le-diagrams that fit in a 2 x 2 box, one for each positroid cell of Gr(2, 4), grouped by the "
    "dimension of the cell. The number of ones in a diagram is the dimension.",
    "Five rows of small box diagrams filled with ones and zeros, from one diagram at the top to six below.",
)
def le_diagrams() -> Figure:
    """A grid of Le-diagrams with their dimensions."""
    fig = cv.canvas()
    cells = enumerate_cells(2, 4)
    diagrams = [le_of_affine(cell) for cell in cells]
    title = f"All {len(diagrams)} Le-diagrams of Gr(2, 4): the number of ones is the dimension"
    cv.heading(
        fig, title, "One diagram for each positroid cell, inside the 2 × 2 box. The pale outline is the box."
    )
    ax = cv.inches(fig)
    size, pitch = 0.3, 0.8
    for row, dimension in enumerate(range(4, -1, -1)):
        group = [diagram for diagram in diagrams if diagram.dimension == dimension]
        y = 5.4 - row * 0.92
        plural = "cell" if len(group) == 1 else "cells"
        ax.text(
            0.55,
            y - size,
            f"dimension {dimension}",
            fontsize=10.5,
            fontweight="bold",
            color=TEXT,
            va="center",
        )
        ax.text(0.55, y - size - 0.26, f"{len(group)} {plural}", fontsize=9, color=MUTED, va="center")
        for position, diagram in enumerate(group):
            _le_boxes(ax, 2.0 + position * pitch, y, diagram, size)
    cv.note(fig, "The Le-condition: a box holding 0 never has a 1 both above it and to its left.")
    return fig


@figure(
    "chord_diagrams",
    "Chord diagrams of four cells",
    "Four positroid cells of Gr(2, 5) drawn as chord diagrams of their bounded affine permutations: an arrow "
    "from i to f(i). A hollow circle marks a loop and a hollow square a coloop.",
    "Four circles with five numbered points each and curved arrows between the points.",
)
def chord_diagrams() -> Figure:
    """Chord diagrams of four affine permutations."""
    fig = cv.canvas()
    cells = enumerate_cells(2, 5)
    chosen = (
        ("the top cell", cells[0]),
        ("a boundary of the top cell", cells[1]),
        ("a cell with a loop", next(cell for cell in cells if cell.loops() and cell.dimension() == 3)),
        ("a cell with a coloop", next(cell for cell in cells if cell.coloops() and cell.dimension() == 3)),
    )
    title = "A positroid cell is a permutation: arrows from i to f(i)"
    cv.heading(
        fig,
        title,
        "Four cells of Gr(2, 5), from the top cell of dimension 6 to cells with a loop or a coloop.",
    )
    text = cv.inches(fig)
    for index, (label, cell) in enumerate(chosen):
        left = 0.3 + index * 2.85
        ax = cv.panel(fig, (left, 2.0, 2.8, 2.8))
        plot_chord_diagram(cell, ax=ax)
        ax.set_title("")
        ax.axis("off")
        centre = left + 1.4
        text.text(centre, 1.72, label, fontsize=11, fontweight="bold", color=TEXT, ha="center", va="center")
        window = ", ".join(str(value) for value in cell.values)
        text.text(centre, 1.42, f"f = ({window})", fontsize=9.5, color=TEXT, ha="center", va="center")
        marks = f"loops {cell.loops() or 'none'} · coloops {cell.coloops() or 'none'}"
        text.text(
            centre,
            1.14,
            f"dimension {cell.dimension()} · {marks}",
            fontsize=8.5,
            color=MUTED,
            ha="center",
            va="center",
        )
    cv.note(
        fig,
        "f is written as a window: its values at 1, ..., 5. A loop is f(i) = i; a coloop is f(i) = i + 5.",
    )
    return fig


@figure(
    "necklace",
    "A Grassmann necklace",
    "The Grassmann necklace of a six-dimensional positroid cell of Gr(3, 6): six subsets placed around a "
    "circle. Going from position i to the next, the element i is removed and one element is added.",
    "A circle with six numbered positions, a three-element set beside each, and a short label on each arc.",
)
def necklace() -> Figure:
    """A Grassmann necklace drawn around the circle."""
    fig = cv.canvas(cv.SQUARE)
    cell = next(c for c in enumerate_cells(3, 6) if c.dimension() == 6 and not c.loops() and not c.coloops())
    sets = necklace_from_affine(cell)
    n = len(sets)
    cv.heading(
        fig,
        "Each step drops i and adds one element",
        f"The Grassmann necklace of a cell of Gr(3, {n}) of dimension {cell.dimension()}.",
    )
    ax = cv.panel(fig, (0.35, 0.55, 6.3, 5.3))
    ax.set_aspect("equal")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=MUTED, linewidth=1.2))
    angles = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    for index, angle in enumerate(angles):
        x, y = float(np.cos(angle)), float(np.sin(angle))
        ax.scatter([x], [y], s=60, color=INK, zorder=3)
        ax.text(0.82 * x, 0.82 * y, str(index + 1), fontsize=11, color=TEXT, ha="center", va="center")
        members = ", ".join(str(member) for member in sets[index])
        ax.text(
            1.42 * x,
            1.34 * y,
            f"I{index + 1} = {{{members}}}",
            fontsize=11.5,
            color=TEXT,
            ha="center",
            va="center",
        )
        following = sets[(index + 1) % n]
        removed, added = set(sets[index]) - set(following), set(following) - set(sets[index])
        change = f"−{min(removed)} +{min(added)}" if removed else "no change"
        middle = angle - np.pi / n
        ax.text(
            1.27 * np.cos(middle),
            1.24 * np.sin(middle),
            change,
            fontsize=9,
            color=MUTED,
            ha="center",
            va="center",
        )
        sweep = np.linspace(angle - 0.2, angle - 2 * np.pi / n + 0.2, 40)
        ax.plot(1.09 * np.cos(sweep), 1.09 * np.sin(sweep), color=COBALT, linewidth=1.4)
        tip = 1.09 * np.array([np.cos(sweep[-1]), np.sin(sweep[-1])])
        before = 1.09 * np.array([np.cos(sweep[-3]), np.sin(sweep[-3])])
        ax.add_patch(
            FancyArrowPatch(
                tuple(before), tuple(tip), arrowstyle="-|>", mutation_scale=14, color=COBALT, linewidth=0
            )
        )
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.5, 1.5)
    ax.axis("off")
    window = ", ".join(str(value) for value in cell.values)
    cv.note(fig, f"The cell has the bounded affine permutation f = ({window}). Its necklace determines it.")
    return fig


@figure(
    "bridge_ladder",
    "Bridges of the top cell of Gr(2, 4)",
    "The bridge decomposition of the top cell of Gr(2, 4). Each of the four bridges adds one positive "
    "coordinate and raises the dimension by one, from a point cell to the top cell.",
    "Four vertical strands joined by four horizontal bars, beside a list of permutations and a matrix.",
)
def bridge_ladder() -> Figure:
    """Bridge ladder of the top cell of Gr(2, 4)."""
    fig = cv.canvas()
    top = enumerate_cells(2, 4)[0]
    decomposition = bridge_decomposition(top)
    count = len(decomposition.bridges)
    title = f"{count} bridges build the top cell of Gr(2, 4), one dimension at a time"
    cv.heading(
        fig,
        title,
        "Vertical strands are the columns 1 to 4; each horizontal bar is a bridge, read from the top down.",
    )
    ax = cv.panel(fig, (0.9, 0.9, 4.3, 4.5))
    plot_bridge_ladder(top, ax=ax)
    ax.set_title("")
    states = [top.values, *decomposition.states]
    chain = [
        (AffinePermutation(tuple(state)).dimension(), ", ".join(str(value) for value in state))
        for state in states
    ]
    matrix = bridge_matrix_symbolic(top)
    lines = (
        ("From the top cell down to a point cell", TEXT, "bold"),
        *((f"dimension {dimension}:   f = ({window})", TEXT, "normal") for dimension, window in chain),
        ("", TEXT, "normal"),
        ("The matrix of the cell in bridge coordinates", TEXT, "bold"),
        *(("", TEXT, "normal") for _ in range(matrix.rows + 1)),
        (f"All {count} coordinates α positive: a totally positive point.", MUTED, "normal"),
    )
    _side_text(fig, 5.9, 5.0, lines, step=0.36)
    entries = cv.inches(fig)
    first = 5.0 - 0.36 * (len(chain) + 3)
    for row in range(matrix.rows):
        for column in range(matrix.cols):
            entry = str(matrix[row, column]).replace("alpha_", "α").replace("*", " ")
            entries.text(
                6.15 + 1.05 * column,
                first - 0.36 * row,
                entry,
                fontsize=10.5,
                color=TEXT,
                ha="center",
                va="center",
            )
    bridges = ", ".join(f"({a}, {b})" for a, b in decomposition.bridges)
    cv.note(fig, f"Bridges in order: {bridges}. The number of bridges equals the dimension of the cell.")
    return fig
