#!/usr/bin/env python3
"""Render the two README assets that are not gallery figures.

``docs/_static/figures/spin.gif``
    A cyclic polytope turning through one revolution: the k = 1, m = 3 amplituhedron of eight points on
    the moment curve. 48 frames of 640 x 480 pixels, looping. The polytope is drawn in the chart
    ``(t, 2 t^2 - 1, 4 t^3 - 3 t)``, an invertible affine image of ``(t, t^2, t^3)`` that keeps every
    face and makes the solid less flat.
``docs/_static/figures/social_preview.png``
    A 1280 x 640 pixel card with the hero composition, for the social preview of the repository.

Both files are drawn in the brand palette and are deterministic: the polytope is exact data, the point
cloud is sampled with a fixed seed, and the renderer is the Agg canvas.

Examples
--------
::

    python scripts/make_readme_assets.py
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "_static" / "figures"

SPIN_FRAMES = 48
SPIN_SIZE = (640, 480)
CARD_SIZE = (1280, 640)
DPI = 100
POINTS = 8


def moment_points() -> list[list[Fraction]]:
    """Eight points ``(1, t, t^2, t^3)`` on the moment curve, with ``t`` evenly spaced in ``[-1, 1]``."""
    ts = [Fraction(2 * index, POINTS - 1) - 1 for index in range(POINTS)]
    return [[Fraction(1), t, t * t, t**3] for t in ts]


def chart(x, y, z):
    """The affine chart ``(x, 2 y - 1, 4 z - 3 x)``; on the moment curve it is ``(T1, T2, T3)`` of ``t``."""
    return x, 2 * y - 1, 4 * z - 3 * x


def spin_figure():
    """The cyclic polytope C(8, 3) on the midnight surface: cobalt faces, cyan edges, foam vertices."""
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.spatial import ConvexHull

    from amplituhedron.viz.palette import COBALT, CYAN, FOAM, MIDNIGHT, SKY, apply_style

    apply_style(dark=True)
    points = np.array([chart(*(float(value) for value in row[1:])) for row in moment_points()])
    fig = plt.figure(figsize=(SPIN_SIZE[0] / DPI, SPIN_SIZE[1] / DPI))
    fig.patch.set_facecolor(MIDNIGHT)
    ax = fig.add_axes((0.0, 0.09, 1.0, 0.9), projection="3d")
    ax.set_facecolor(MIDNIGHT)
    hull = ConvexHull(points)
    triangles = [points[simplex] for simplex in hull.simplices]
    faces = Poly3DCollection(triangles, facecolor=COBALT, edgecolor=CYAN, linewidths=1.3, alpha=0.3)
    ax.add_collection3d(faces)
    ts = np.linspace(-1.0, 1.0, 160)
    ax.plot(*chart(ts, ts**2, ts**3), color=SKY, linewidth=0.9, alpha=0.8)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=26, color=FOAM, depthshade=False)
    for axis_limits in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        axis_limits(-1.0, 1.0)
    ax.set_box_aspect((1.0, 1.0, 1.0), zoom=0.95)
    ax.set_axis_off()
    fig.text(
        0.5,
        0.055,
        "k = 1, m = 3: the cyclic polytope of eight points on the moment curve",
        ha="center",
        va="center",
        fontsize=9.5,
        color=SKY,
    )
    return fig


def make_spin(path: Path) -> Path:
    """Write the turning polytope as a looping GIF."""
    from amplituhedron.viz.animation import rotate_3d

    return rotate_3d(spin_figure, path, frames=SPIN_FRAMES, dpi=DPI)


def make_social_preview(path: Path) -> Path:
    """Write the social card: the splash gradient, the sampled point cloud, the wordmark and the tagline."""
    import matplotlib.pyplot as plt
    import numpy as np

    from amplituhedron.viz.gallery._overview_data import hero_cloud
    from amplituhedron.viz.palette import CYAN, FOAM, MIDNIGHT, SKY, apply_style, splash_cmap

    apply_style(dark=True)
    fig = plt.figure(figsize=(CARD_SIZE[0] / DPI, CARD_SIZE[1] / DPI))
    fig.patch.set_facecolor(MIDNIGHT)
    back = fig.add_axes((0, 0, 1, 1))
    x, y = np.meshgrid(np.linspace(0, 1, 320), np.linspace(0, 1, 160))
    glow = np.exp(-(((x - 0.74) / 0.28) ** 2 + ((y - 0.5) / 0.42) ** 2))
    shade = 0.03 + 0.14 * x + 0.08 * (1 - y) + 0.2 * glow
    back.imshow(
        shade, cmap=splash_cmap(), vmin=0, vmax=1, aspect="auto", origin="lower", interpolation="bicubic"
    )
    back.axis("off")

    points = hero_cloud()
    height = (points[:, 1] - points[:, 1].min()) / np.ptp(points[:, 1])
    ax = fig.add_axes((0.57, 0.13, 0.39, 0.74))
    ax.patch.set_alpha(0)
    ax.scatter(points[:, 0], points[:, 1], s=90, color=CYAN, alpha=0.03, linewidths=0)
    ax.scatter(points[:, 0], points[:, 1], s=6, color=splash_cmap()(0.72 + 0.28 * height), linewidths=0)
    ax.axis("off")

    left = 0.07
    fig.text(left, 0.64, "Amplituhedron", fontsize=54, fontweight="bold", color=FOAM, va="center")
    fig.text(left, 0.485, "A laboratory for positive geometry", fontsize=22, color=FOAM, va="center")
    topics = "positive Grassmannians · positroids · canonical forms · amplitudes"
    fig.text(left, 0.375, topics, fontsize=12.5, color=SKY, va="center")
    promise = "exact arithmetic, and a status label on every result"
    fig.text(left, 0.31, promise, fontsize=12.5, color=SKY, va="center")
    note = (
        "The cloud is a projection of 1500 sampled points of A(n=7, k=2, m=2), not the amplituhedron itself."
    )
    fig.text(left, 0.1, note, fontsize=8.5, color=SKY, va="center", alpha=0.9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=MIDNIGHT)
    plt.close(fig)
    return path


def main() -> int:
    """Render both assets and print what was written; return the process exit status."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(ROOT / "src"))
    import matplotlib

    matplotlib.use("Agg")
    for path in (make_spin(TARGET / "spin.gif"), make_social_preview(TARGET / "social_preview.png")):
        size = path.stat().st_size
        print(f"wrote   {path.relative_to(ROOT)}  {size / 1024:.0f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
