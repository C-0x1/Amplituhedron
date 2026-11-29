"""Private small plots for the README mosaics: one compact, tick-free drawing for each topic.

Every function draws into the axes it is given, using the same library calls as the full figures of the
gallery, and returns nothing. :func:`bare` removes ticks and spines afterwards.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from matplotlib.axes import Axes

from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.positroids.poset import closure_poset
from amplituhedron.tree.projections import apply, pca_projection
from amplituhedron.viz.gallery import _amplituhedron_data as amplituhedron_data
from amplituhedron.viz.gallery import _cluster_draw as cluster
from amplituhedron.viz.gallery import _forms_support as forms
from amplituhedron.viz.gallery import _numerics_data as numerics
from amplituhedron.viz.gallery import _physics_data as physics
from amplituhedron.viz.palette import (
    CATEGORICAL_LIGHT,
    COBALT,
    HAIRLINE,
    INK,
    MUTED,
    SEQUENTIAL,
    diverging_cmap,
    sequential_cmap,
)
from amplituhedron.viz.posets import plot_hasse

__all__: list[str] = []

Thumbnail = Callable[[Axes], None]


def bare(ax: Axes, frame: bool = True) -> None:
    """Remove ticks, labels and the grid; keep a hairline frame unless ``frame`` is false."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.minorticks_off()
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(frame)
        spine.set_color(HAIRLINE)
        spine.set_linewidth(0.8)


def matrix(ax: Axes) -> None:
    """The entries of a sampled totally positive 3 x 6 matrix, signed."""
    entries = np.array([[float(x) for x in row] for row in sample_positive(3, 6, "cauchy", seed=3).matrix])
    reach = float(np.abs(entries).max())
    ax.imshow(entries, cmap=diverging_cmap(), vmin=-reach, vmax=reach, aspect="auto")


def minors(ax: Axes) -> None:
    """The twenty maximal minors of a sampled totally positive 3 x 6 matrix, sorted."""
    values = sorted(float(v) for v in maximal_minors(sample_positive(3, 6, "cauchy", seed=3).matrix).values())
    ax.bar(range(len(values)), values, width=0.62, color=COBALT, linewidth=0)
    ax.set_yscale("log")


def hasse(ax: Axes) -> None:
    """The closure poset of the 33 cells of Gr(2, 4)."""
    plot_hasse(closure_poset(2, 4), ax=ax)
    ax.margins(0.08)


def cloud(ax: Axes) -> None:
    """Sampled points of A(6, 2, 2) in two principal components."""
    coords = amplituhedron_data.cloud()["coords"]
    shadow = apply(pca_projection(coords, 2), coords)
    ax.scatter(shadow[:, 0], shadow[:, 1], s=4, color=COBALT, alpha=0.55, linewidths=0)


def kermit(ax: Axes) -> None:
    """The same sampled points coloured by the kermit cell that contains each."""
    data = amplituhedron_data.cloud()
    shadow = apply(pca_projection(data["coords"], 2), data["coords"])
    for index, cell in enumerate(data["cells"]):
        mask = np.array([found == [cell] for found in data["located"]])
        ax.scatter(shadow[mask, 0], shadow[mask, 1], s=4, color=CATEGORICAL_LIGHT[index], linewidths=0)


def degeneration(ax: Axes) -> None:
    """Boundary brackets along a collinear limit, on logarithmic axes."""
    ts, report = amplituhedron_data.collinear_family()
    xs = [float(t) for t in ts]
    for labels, values in report.value["brackets"].items():
        main = bool(report.value["orders"][labels])
        ys = [abs(float(value)) for value in values]
        ax.plot(xs, ys, color=COBALT if main else MUTED, linewidth=1.6 if main else 0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()


def form(ax: Axes) -> None:
    """The canonical function of the pentagon, on a logarithmic colour scale."""
    extent, values = forms.heat_map(160)
    ax.imshow(
        np.log10(values), origin="lower", extent=extent, cmap=sequential_cmap(), aspect="equal", vmax=1.0
    )
    closed = np.vstack([forms.POINTS, forms.POINTS[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color=INK, linewidth=1.0)
    ax.set_xlim(-1.0, 13.0)
    ax.set_ylim(-1.0, 11.0)


def adjoint(ax: Axes) -> None:
    """The adjoint conic of the pentagon through its residual points."""
    xs, ys = np.linspace(-47, 38, 240), np.linspace(-8, 56, 240)
    ax.contour(xs, ys, forms.adjoint_field(xs, ys), levels=[0.0], colors=[COBALT], linewidths=1.3)
    closed = np.vstack([forms.POINTS, forms.POINTS[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color=INK, linewidth=1.0)
    points = np.array([point for _, point in forms.residual_points()])
    ax.scatter(
        points[:, 0], points[:, 1], s=12, facecolors="#FFFFFF", edgecolors=INK, linewidths=0.9, zorder=3
    )
    ax.set_aspect("equal")


def amplitudes(ax: Axes) -> None:
    """Parke-Taylor against Berends-Giele values of the MHV amplitude: all on the diagonal."""
    rows = physics.mhv_comparison(ns=(4, 5, 6, 7), seeds=5)
    sizes = [abs(float(formula)) for _, _, formula in rows]
    reach = (min(sizes) / 4, max(sizes) * 4)
    ax.plot(reach, reach, color=MUTED, linewidth=0.8)
    for n, shade in zip((4, 5, 6, 7), SEQUENTIAL[1:], strict=True):
        xs = [abs(float(formula)) for m, _, formula in rows if m == n]
        ys = [abs(float(recursion)) for m, recursion, _ in rows if m == n]
        ax.scatter(xs, ys, s=11, color=shade, linewidths=0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")


def cross_ratios(ax: Axes) -> None:
    """Hexagon cross-ratios of sampled positive kinematics."""
    points = physics.cross_ratio_cloud()
    ax.scatter(
        points[:, 0], points[:, 1], c=points[:, 2], cmap=sequential_cmap(), s=4, vmin=0, vmax=1, linewidths=0
    )
    ax.plot([0, 1], [1, 0], color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def box(ax: Axes) -> None:
    """The box function on a logarithmic grid."""
    grid, values = cluster.box_grid()
    ax.pcolormesh(grid, grid, np.ma.masked_invalid(values), shading="nearest", cmap=sequential_cmap())
    ax.set_xscale("log")
    ax.set_yscale("log")


def associahedron(ax: Axes) -> None:
    """The exchange graph of Gr(2, 6) in its planar drawing."""
    graph, pos = cluster.schlegel(6)
    for a, b in graph.edges():
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=MUTED, linewidth=0.9, zorder=1)
    points = np.array(list(pos.values()))
    ax.scatter(points[:, 0], points[:, 1], s=20, color=COBALT, zorder=3, linewidths=0)
    ax.set_aspect("equal")
    ax.margins(0.12)


def precision(ax: Axes) -> None:
    """Error of Hilbert determinants against the working precision."""
    for (_, sweep), shade in zip(numerics.precision_rows().items(), SEQUENTIAL[1:], strict=False):
        digits = [row["digits"] for row in sweep]
        errors = [min(float(row["rel_error"]), 1.0) for row in sweep]
        ax.plot(digits, errors, color=shade, linewidth=1.2)
    ax.set_yscale("log")
