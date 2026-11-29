"""Animated GIFs: a three-dimensional figure turning, and a one-parameter family of figures."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from amplituhedron.core.errors import ValidationError

__all__ = ["animate_family", "frame_count", "rotate_3d"]
__features__ = ()

FRAME_MILLISECONDS = 80


def _frame(fig: Figure) -> Image.Image:
    """Rasterise a figure through the Agg canvas into an RGB image."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())[..., :3]
    return Image.fromarray(np.ascontiguousarray(pixels))


def _save_gif(images: Sequence[Image.Image], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        target,
        save_all=True,
        append_images=list(images[1:]),
        duration=FRAME_MILLISECONDS,
        loop=0,
    )
    return target


def rotate_3d(fig_builder: Callable[[], Figure], path: str | Path, frames: int = 36, dpi: int = 80) -> Path:
    """Write a GIF of a three-dimensional figure turning through a full revolution.

    Parameters
    ----------
    fig_builder
        Builder returning a matplotlib figure whose first axes is three-dimensional.
    path
        Destination ``.gif`` file.
    frames
        Number of frames (at least two).
    dpi
        Resolution of each frame.

    Returns
    -------
    Path
        The GIF written.

    Raises
    ------
    ValidationError
        If fewer than two frames are requested or the figure has no three-dimensional axes.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> from amplituhedron.viz.geometry3d import plot_moment_curve
    >>> with tempfile.TemporaryDirectory() as d:
    ...     out = rotate_3d(
    ...         lambda: plot_moment_curve([0.0, 0.5, 1.0]), pathlib.Path(d) / "m.gif", frames=3, dpi=40
    ...     )
    ...     frame_count(out)
    3
    """
    if frames < 2:
        raise ValidationError("a rotation needs at least two frames")
    fig = fig_builder()
    if not isinstance(fig, Figure) or not fig.axes or fig.axes[0].name != "3d":
        if isinstance(fig, Figure):
            plt.close(fig)
        raise ValidationError("rotate_3d needs a figure whose first axes are three-dimensional")
    axes: Any = fig.axes[0]
    fig.set_dpi(dpi)
    images: list[Image.Image] = []
    try:
        for index in range(frames):
            axes.view_init(elev=20.0, azim=360.0 * index / frames)
            images.append(_frame(fig))
    finally:
        plt.close(fig)
    return _save_gif(images, path)


def animate_family(
    builder: Callable[[float], Figure], ts: Sequence[float], path: str | Path, dpi: int = 80
) -> Path:
    """Write a GIF with one frame per parameter value, in the order given.

    Parameters
    ----------
    builder
        Builder returning a matplotlib figure for one parameter value.
    ts
        Parameter values, one frame each.
    path
        Destination ``.gif`` file.
    dpi
        Resolution of each frame.

    Returns
    -------
    Path
        The GIF written.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import matplotlib.pyplot as plt
    >>> def build(t):
    ...     fig, ax = plt.subplots(figsize=(3, 2))
    ...     _ = ax.plot([0.0, 1.0], [0.0, t])
    ...     return fig
    >>> with tempfile.TemporaryDirectory() as d:
    ...     out = animate_family(build, [0.5, 1.0, 2.0], pathlib.Path(d) / "f.gif", dpi=40)
    ...     frame_count(out)
    3
    """
    if not len(ts):
        raise ValidationError("an animation needs at least one parameter value")
    images: list[Image.Image] = []
    for value in ts:
        fig = builder(float(value))
        fig.set_dpi(dpi)
        try:
            images.append(_frame(fig))
        finally:
            plt.close(fig)
    return _save_gif(images, path)


def frame_count(path: str | Path) -> int:
    """Number of frames in an animated GIF.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = pathlib.Path(d) / "one.gif"
    ...     _ = _save_gif([Image.new("RGB", (4, 4))], p)
    ...     frame_count(p)
    1
    """
    with Image.open(path) as image:
        return int(getattr(image, "n_frames", 1))
