"""Animated GIFs: turning three-dimensional figures and parameter families."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest
from PIL import Image

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.animation import animate_family, frame_count, rotate_3d
from amplituhedron.viz.geometry3d import plot_moment_curve


def test_rotate_3d_writes_gif_with_requested_frames(tmp_path):
    out = rotate_3d(lambda: plot_moment_curve([0.0, 0.5, 1.0]), tmp_path / "turn.gif", frames=4, dpi=40)
    assert out.stat().st_size > 0
    assert frame_count(out) == 4
    with Image.open(out) as image:
        assert image.format == "GIF"


def test_rotate_3d_is_deterministic(tmp_path):
    a = rotate_3d(lambda: plot_moment_curve([0.0, 0.5, 1.0]), tmp_path / "a.gif", frames=4, dpi=40)
    b = rotate_3d(lambda: plot_moment_curve([0.0, 0.5, 1.0]), tmp_path / "b.gif", frames=4, dpi=40)
    assert a.read_bytes() == b.read_bytes()


def test_rotate_3d_refuses_two_dimensional_figures(tmp_path):
    def flat():
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0])
        return fig

    with pytest.raises(ValidationError, match="three-dimensional"):
        rotate_3d(flat, tmp_path / "flat.gif", frames=4, dpi=40)


def test_rotate_3d_needs_two_frames(tmp_path):
    with pytest.raises(ValidationError, match="two frames"):
        rotate_3d(lambda: plot_moment_curve([0.0, 1.0]), tmp_path / "one.gif", frames=1)


def test_animate_family_has_one_frame_per_parameter(tmp_path):
    def build(t):
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0.0, 1.0], [0.0, t])
        return fig

    out = animate_family(build, [0.5, 1.0, 2.0], tmp_path / "family.gif", dpi=40)
    assert frame_count(out) == 3


def test_animate_family_refuses_empty_parameter_list(tmp_path):
    with pytest.raises(ValidationError, match="at least one"):
        animate_family(lambda t: plt.figure(), [], tmp_path / "none.gif")
