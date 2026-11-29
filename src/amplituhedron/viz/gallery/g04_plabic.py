"""Gallery figures: plabic graphs (the top cell, square moves, face labels, trips, a gallery, boundaries)."""

from __future__ import annotations

from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

from amplituhedron.positroids import plabic_moves
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.oh import bases_of_cell
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.positroids.plabic_faces import boundary_face_labels, face_labels
from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _plabic_draw as pd
from amplituhedron.viz.palette import COBALT, HAIRLINE, INK, MUTED, PAPER, TEXT

__all__ = [
    "boundary_poset_slice",
    "face_labels36",
    "plabic_gallery",
    "plabic_top24",
    "square_move",
    "trips",
]

Lines = tuple[tuple[str, str, str], ...]


def _window(cell: AffinePermutation) -> str:
    return "(" + ", ".join(str(value) for value in cell.values) + ")"


def _names(G: PlabicGraph, cell: AffinePermutation) -> list[str]:
    return [pd.name(label) for label in face_labels(G, cell)]


def _legend(fig: Figure, x: float, y: float) -> None:
    """The two vertex colours, explained once."""
    ax = cv.inches(fig)
    for offset, (face, text) in enumerate(((PAPER, "white vertex"), (INK, "black vertex"))):
        ax.scatter([x], [y - 0.3 * offset], s=70, facecolors=face, edgecolors=INK, linewidths=1.2)
        ax.text(x + 0.2, y - 0.3 * offset, text, fontsize=9.5, color=MUTED, va="center")


@figure(
    "plabic_top24",
    "Plabic graph of the top cell of Gr(2, 4)",
    "The reduced plabic graph of the top cell of the positive Grassmannian Gr(2, 4), built from its bridge "
    "decomposition. It has five faces, one more than the dimension of the cell, and each face carries a "
    "Plucker coordinate.",
    "A disk with four numbered boundary points joined to a square of two white and two black vertices, "
    "with a two-digit label in each of the five faces.",
)
def plabic_top24() -> Figure:
    """Plabic graph of the top cell of Gr(2, 4)."""
    fig = cv.canvas()
    cell = AffinePermutation.top_cell(2, 4)
    G = PlabicGraph.from_affine(cell)
    counts = G.counts()
    sizes = f"{counts['faces']} faces, {cell.dimension()} dimensions"
    title = f"{sizes}: the plabic graph of the top cell of Gr(2, 4)"
    cv.heading(fig, title, "Each face carries a Plücker coordinate; the trips recover the permutation.")
    ax = cv.panel(fig, (0.9, 0.7, 4.75, 4.75))
    pd.draw(ax, G, labels=_names(G, cell), vertex_size=150, font=13)
    trip = ", ".join(f"{i} → {j}" for i, j in enumerate(G.trip_permutation(), start=1))
    lines: Lines = (
        ("What the graph holds", TEXT, "bold"),
        (f"{counts['internal_vertices']} internal vertices, {counts['edges']} edges", TEXT, "normal"),
        (f"{counts['faces']} faces = dimension {cell.dimension()} + 1", TEXT, "normal"),
        (f"reduced: {'yes' if G.is_reduced() else 'no'}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("What the trips give", TEXT, "bold"),
        (f"{trip}", TEXT, "normal"),
        (f"bounded affine permutation f = {_window(G.affine())}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("The face labels form a cluster:", MUTED, "normal"),
        ("positive on the cell, and enough to fix every minor.", MUTED, "normal"),
    )
    cv.column(fig, 6.6, 4.9, lines)
    _legend(fig, 6.7, 1.05)
    cv.note(fig, "A face is labelled by the ends of the trips that keep it on their left.")
    return fig


@figure(
    "square_move",
    "A square move on a plabic graph",
    "A square move on the plabic graph of the top cell of Gr(2, 4): the colours of the four vertices of the "
    "square face are exchanged, and the label of that face changes from 24 to 13. The trip permutation "
    "stays the same.",
    "Two disks side by side with the same graph and opposite vertex colours, joined by an arrow; the label "
    "of the central face differs.",
)
def square_move() -> Figure:
    """A square move, before and after, with face labels."""
    fig = cv.canvas()
    cell = AffinePermutation.top_cell(2, 4)
    before = PlabicGraph.from_affine(cell)
    square = plabic_moves.square_faces(before)[0]
    after = plabic_moves.square_move(before, square)
    names = (_names(before, cell), _names(after, cell))
    changed = next(t for t, (old, new) in enumerate(zip(*names, strict=True)) if old != new)
    old, new = names[0][changed], names[1][changed]
    title = f"A square move swaps the colours and changes one face label: {old} becomes {new}"
    same = before.trip_permutation() == after.trip_permutation()
    cv.heading(
        fig,
        title,
        f"Top cell of Gr(2, 4). The trip permutation is {'unchanged' if same else 'changed'}; "
        "the four outer labels stay.",
    )
    for left, graph, labels, caption in (
        (1.0, before, names[0], "before"),
        (7.0, after, names[1], "after"),
    ):
        ax = cv.panel(fig, (left, 1.0, 4.0, 4.0))
        pd.draw(ax, graph, labels=labels, vertex_size=130, font=12.5, emphasised=(changed,))
        ax.text(0, -1.5, caption, fontsize=11, fontweight="bold", color=TEXT, ha="center", va="center")
        ax.set_ylim(-1.62, 1.28)
    middle = cv.inches(fig)
    middle.add_patch(
        FancyArrowPatch(
            (5.35, 3.15), (6.65, 3.15), arrowstyle="-|>", mutation_scale=16, color=COBALT, linewidth=1.6
        )
    )
    middle.text(6.0, 3.45, "square move", fontsize=10.5, color=TEXT, ha="center", va="center")
    others = sorted(name for t, name in enumerate(names[0]) if t != changed)
    partner = {name: next(other for other in others if not set(name) & set(other)) for name in others}
    products = sorted({" ".join(sorted((f"p{name}", f"p{partner[name]}"))) for name in others})
    cv.note(
        fig,
        f"The two labels are tied by a three-term Plücker relation: p{new} p{old} = {products[0]} + "
        f"{products[1]}. All terms are positive, so the new coordinate is positive too.",
    )
    return fig


@figure(
    "face_labels36",
    "Face labels of the top cell of Gr(3, 6)",
    "The plabic graph of the top cell of Gr(3, 6) with its ten face labels. The six faces on the boundary "
    "carry the cyclic intervals of the Grassmann necklace; the four inner faces complete a cluster of ten "
    "Plucker coordinates.",
    "A disk with six numbered boundary points, twelve vertices and a three-digit label in each of ten faces.",
)
def face_labels36() -> Figure:
    """Face labels of the top cell of Gr(3, 6)."""
    fig = cv.canvas()
    cell = AffinePermutation.top_cell(3, 6)
    G = PlabicGraph.from_affine(cell)
    labels = face_labels(G, cell)
    outer = boundary_face_labels(G, cell)
    inner = sorted(set(labels) - outer)
    title = f"{len(labels)} face labels of Gr(3, 6): {len(outer)} on the boundary and {len(inner)} inside"
    cv.heading(fig, title, "The plabic graph of the top cell. Inner labels are set in bold.")
    ax = cv.panel(fig, (0.75, 0.6, 5.0, 5.0))
    bold = tuple(t for t, label in enumerate(labels) if label not in outer)
    pd.draw(ax, G, labels=[pd.name(label) for label in labels], vertex_size=95, font=11, emphasised=bold)
    lines: Lines = (
        ("On the boundary: the Grassmann necklace", TEXT, "bold"),
        (",  ".join(pd.name(label) for label in sorted(outer)), TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Inside", TEXT, "bold"),
        (",  ".join(pd.name(label) for label in inner), TEXT, "normal"),
        ("", TEXT, "normal"),
        (f"{len(labels)} labels = dimension {cell.dimension()} + 1", TEXT, "normal"),
        (f"square faces ready for a move: {len(plabic_moves.square_faces(G))}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("The ten coordinates are positive on the cell, and", MUTED, "normal"),
        ("every other Plücker coordinate is a subtraction-free", MUTED, "normal"),
        ("expression in them.", MUTED, "normal"),
    )
    cv.column(fig, 6.6, 5.15, lines)
    _legend(fig, 6.7, 1.05)
    cv.note(fig, "A label lists the ends of the trips that keep the face on their left: three for each face.")
    return fig


@figure(
    "trips",
    "Trips through a plabic graph",
    "The four trips through the plabic graph of the top cell of Gr(2, 4), one in each panel. A trip starts "
    "at a boundary point, turns left at every white vertex and right at every black vertex, and ends at "
    "the image of its starting point under the permutation.",
    "Four copies of one graph in a disk, each with a different highlighted path between two boundary points.",
)
def trips() -> Figure:
    """Trips through a plabic graph with the turning rule."""
    fig = cv.canvas()
    cell = AffinePermutation.top_cell(2, 4)
    G = PlabicGraph.from_affine(cell)
    pos = pd.layout(G)
    cv.heading(
        fig,
        "Turn left at white, right at black: the trip from i ends at f(i)",
        "The four trips through the plabic graph of the top cell of Gr(2, 4).",
    )
    text = cv.inches(fig)
    for start in range(1, G.n + 1):
        left = 0.3 + (start - 1) * 2.85
        ax = cv.panel(fig, (left, 1.95, 2.8, 2.8))
        pd.draw(ax, G, pos=pos, vertex_size=85, font=10.5)
        end = pd.draw_trip(ax, G, pos, start)
        steps = len(G.trip(start)[1])
        centre = left + 1.4
        text.text(
            centre,
            1.62,
            f"{start} → {end}",
            fontsize=12,
            fontweight="bold",
            color=TEXT,
            ha="center",
            va="center",
        )
        text.text(
            centre,
            1.3,
            f"{steps} edges, f({start}) = {cell(start)}",
            fontsize=9.5,
            color=MUTED,
            ha="center",
            va="center",
        )
    cv.note(
        fig,
        f"Read modulo 4, the ends give f = {_window(G.affine())}, the affine permutation of the cell.",
    )
    return fig


def _gallery_cells() -> list[AffinePermutation]:
    """Six cells of Gr(2, 5): one of each dimension from 6 to 2, and one with a loop."""
    cells = enumerate_cells(2, 5)
    plain = [cell for cell in cells if not cell.loops() and not cell.coloops()]
    chosen = [next(cell for cell in plain if cell.dimension() == d) for d in (6, 5, 4, 3)]
    chosen.append(next(cell for cell in cells if cell.dimension() == 3 and cell.loops()))
    chosen.append(next(cell for cell in cells if cell.dimension() == 2 and cell.coloops()))
    return chosen


@figure(
    "plabic_gallery",
    "Plabic graphs of six cells of Gr(2, 5)",
    "Reduced plabic graphs of six positroid cells of Gr(2, 5), from the top cell of dimension 6 down to a "
    "cell of dimension 2. A lower cell has fewer faces; a loop or a coloop appears as a single vertex "
    "hanging from the boundary.",
    "Six disks in two rows, each with five numbered boundary points and a small graph of white and black "
    "vertices, with a short description beside each.",
)
def plabic_gallery() -> Figure:
    """Plabic graphs of six cells of Gr(2, 5)."""
    fig = cv.canvas()
    cells = _gallery_cells()
    cv.heading(
        fig,
        "One face fewer for every dimension lost: six cells of Gr(2, 5)",
        "Reduced plabic graphs with their face labels. The number of faces is always the dimension plus one.",
    )
    text = cv.inches(fig)
    for index, cell in enumerate(cells):
        G = PlabicGraph.from_affine(cell)
        left = 0.35 + (index % 3) * 3.85
        bottom = 3.15 if index < 3 else 0.72
        ax = cv.panel(fig, (left, bottom, 2.3, 2.3))
        pd.draw(ax, G, labels=_names(G, cell), vertex_size=55, font=8.5)
        x, y = left + 2.4, bottom + 1.55
        text.text(
            x, y, f"dimension {cell.dimension()}", fontsize=10.5, fontweight="bold", color=TEXT, va="center"
        )
        text.text(x, y - 0.3, f"f = {_window(cell)}", fontsize=9, color=TEXT, va="center")
        text.text(x, y - 0.58, f"{G.counts()['faces']} faces", fontsize=9, color=MUTED, va="center")
        marks = [f"loop at {i}" for i in cell.loops()] + [f"coloop at {i}" for i in cell.coloops()]
        text.text(x, y - 0.86, ", ".join(marks), fontsize=9, color=MUTED, va="center")
    cv.note(
        fig,
        "A black vertex hanging from the boundary is a loop (a zero column); a white one is a coloop. "
        "A coloop belongs to every face label and a loop to none.",
    )
    return fig


@figure(
    "boundary_poset_slice",
    "The top cell of Gr(2, 4) and its boundaries",
    "The top cell of Gr(2, 4) with its four boundaries of codimension one, each drawn as a plabic graph. On "
    "each boundary exactly one of the six Plucker coordinates vanishes, and it is a consecutive one.",
    "One disk with a graph at the top, joined by four lines to four smaller disks below it.",
)
def boundary_poset_slice() -> Figure:
    """A cell with its codimension-one boundaries."""
    fig = cv.canvas()
    top = AffinePermutation.top_cell(2, 4)
    full = bases_of_cell(top)
    lower = boundary_cells(top)
    lost = [sorted(full - bases_of_cell(cell)) for cell in lower]
    order = sorted(range(len(lower)), key=lambda t: lost[t])
    title = f"The top cell of Gr(2, 4) has {len(lower)} boundaries: each sets one consecutive minor to zero"
    cv.heading(
        fig,
        title,
        "A boundary of codimension one removes one edge of the plabic graph, and one face with it.",
    )
    lines = cv.inches(fig)
    ax = cv.panel(fig, (5.025, 3.72, 1.95, 1.95))
    G = PlabicGraph.from_affine(top)
    pd.draw(ax, G, labels=_names(G, top), vertex_size=55, font=8.5)
    lines.text(
        7.2, 4.95, f"dimension {top.dimension()}", fontsize=10.5, fontweight="bold", color=TEXT, va="center"
    )
    lines.text(7.2, 4.65, f"f = {_window(top)}", fontsize=9.5, color=TEXT, va="center")
    lines.text(7.2, 4.37, f"all {len(full)} minors positive", fontsize=9.5, color=MUTED, va="center")
    for slot, t in enumerate(order):
        cell = lower[t]
        left = 0.75 + slot * 2.8
        lines.plot([6.0, left + 1.05], [3.68, 3.14], color=HAIRLINE, linewidth=1.4, zorder=0)
        ax = cv.panel(fig, (left, 0.97, 2.1, 2.1))
        H = PlabicGraph.from_affine(cell)
        pd.draw(ax, H, labels=_names(H, cell), vertex_size=55, font=8.5)
        zero = ", ".join(f"p{pd.name(label)}" for label in lost[t])
        centre = left + 1.05
        lines.text(
            centre,
            0.8,
            f"{zero} = 0",
            fontsize=10.5,
            fontweight="bold",
            color=TEXT,
            ha="center",
            va="center",
        )
        lines.text(
            centre,
            0.53,
            f"dimension {cell.dimension()} · f = {_window(cell)}",
            fontsize=9,
            color=MUTED,
            ha="center",
            va="center",
        )
    return fig
