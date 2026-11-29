"""The README assets that are not gallery figures: the turning polytope and the social card."""

from __future__ import annotations

import importlib.util
from fractions import Fraction
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "docs" / "_static" / "figures"
SPIN = FIGURES / "spin.gif"
CARD = FIGURES / "social_preview.png"
MEGABYTE = 1024 * 1024


def load_script():
    spec = importlib.util.spec_from_file_location(
        "make_readme_assets", REPO / "scripts" / "make_readme_assets.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_both_assets_exist():
    assert SPIN.is_file(), "run python scripts/make_readme_assets.py"
    assert CARD.is_file(), "run python scripts/make_readme_assets.py"


def test_the_animation_has_enough_frames_and_is_small():
    with Image.open(SPIN) as image:
        assert image.format == "GIF"
        assert image.n_frames >= 24
        assert image.size == (640, 480)
        assert image.info.get("loop") == 0, "the animation must loop for ever"
    assert SPIN.stat().st_size < 3 * MEGABYTE


def test_the_animation_is_drawn_on_the_midnight_surface():
    with Image.open(SPIN) as image:
        corner = image.convert("RGB").getpixel((3, 3))
    assert all(abs(channel - expected) <= 6 for channel, expected in zip(corner, (0x0A, 0x14, 0x30)))


def test_the_social_card_has_the_size_github_asks_for():
    with Image.open(CARD) as image:
        assert image.format == "PNG"
        assert image.size == (1280, 640)
    assert CARD.stat().st_size < MEGABYTE


def test_the_polytope_is_eight_exact_points_on_the_moment_curve():
    script = load_script()
    points = script.moment_points()
    assert len(points) == 8
    assert all(isinstance(value, Fraction) for row in points for value in row)
    assert all(row == [1, row[1], row[1] ** 2, row[1] ** 3] for row in points)
    assert [row[1] for row in points] == sorted(row[1] for row in points)
    assert (points[0][1], points[-1][1]) == (-1, 1)


def test_the_drawing_chart_is_an_invertible_affine_image_of_the_moment_curve():
    script = load_script()
    t = Fraction(3, 7)
    assert script.chart(t, t**2, t**3) == (t, 2 * t**2 - 1, 4 * t**3 - 3 * t)
    # The linear part has determinant 1 * 2 * 4 = 8, so faces of the polytope are kept.
    origin = script.chart(0, 0, 0)
    columns = [
        tuple(a - b for a, b in zip(script.chart(*unit), origin))
        for unit in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    ]
    (a, b, c), (d, e, f), (g, h, i) = columns
    assert a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) == 8


def test_rendering_into_a_folder_writes_a_looping_gif_and_the_card(tmp_path):
    script = load_script()
    script.SPIN_FRAMES = 3
    spin = script.make_spin(tmp_path / "spin.gif")
    card = script.make_social_preview(tmp_path / "card.png")
    with Image.open(spin) as image:
        assert image.n_frames == 3 and image.size == (640, 480)
    with Image.open(card) as image:
        assert image.size == (1280, 640)
