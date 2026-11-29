"""Tests of the README visuals, the thumbnails behind the mosaics and the repository counts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pytest

from amplituhedron.viz import palette
from amplituhedron.viz.figures import registered_figures, render
from amplituhedron.viz.gallery import _overview_data as overview
from amplituhedron.viz.gallery import _thumbnails as thumbs
from amplituhedron.viz.gallery import g11_readme

IDS = ["hero_light", "stats_strip", "divider", "engines_grid", "notebook_mosaic", "palette_strip"]
SIZES = {"stats_strip": g11_readme.STRIP, "divider": g11_readme.RULE}
PROJECTED = {"hero_light", "engines_grid", "notebook_mosaic"}
ROOT = Path(__file__).resolve().parents[4]


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g11_readme, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g11_readme, id, projected=id in PROJECTED, size=SIZES.get(id), text=id != "divider")


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g11_readme, IDS, tmp_path)


def test_the_strips_have_their_stated_pixel_sizes(checks):
    stats = mpimg.imread(checks.FIGURES / "stats_strip.png")
    rule = mpimg.imread(checks.FIGURES / "divider.png")
    assert stats.shape[:2] == (520, 3200) and rule.shape[:2] == (180, 3200)


def test_the_divider_is_transparent_outside_the_wave(tmp_path):
    render("divider", tmp_path, dpi=100)
    pixels = mpimg.imread(tmp_path / "divider.png")
    assert pixels.shape[2] == 4, "the file has an alpha channel"
    alpha = pixels[:, :, 3]
    assert alpha[0, 0] == 0 and alpha[-1, -1] == 0 and alpha[:, :10].max() == 0
    assert 0.01 < float((alpha > 0).mean()) < 0.4


def test_repository_counts_match_the_checkout():
    counts = overview.repository_counts()
    assert counts["notebooks"] == len(list((ROOT / "notebooks" / "src").glob("[0-9][0-9]_*.py"))) == 22
    assert counts["figures"] == len(registered_figures()) and counts["figures"] >= 66
    assert counts["modules"] == sum(overview.module_counts().values()) > 250
    assert counts["features"] <= counts["features in the catalogue"] and counts["test functions"] > 2000


def test_the_hero_cloud_is_computed_once_and_is_two_dimensional():
    cloud = overview.hero_cloud()
    assert cloud is overview.hero_cloud() and cloud.shape == (1500, 2)
    assert abs(float(cloud.mean())) < 1e-9, "principal components are centred"


def test_every_notebook_of_the_mosaic_exists_under_its_topic():
    names = {
        int(path.name[:2]): path.stem[3:] for path in (ROOT / "notebooks" / "src").glob("[0-9][0-9]_*.py")
    }
    assert len(g11_readme.NOTEBOOKS) == 12 and len({number for number, _, _ in g11_readme.NOTEBOOKS}) == 12
    for number, topic, _ in g11_readme.NOTEBOOKS:
        words = topic.lower().replace(" ", "_")
        assert names[number].startswith(words), (number, topic, names[number])


THUMBNAILS = sorted(
    name
    for name in vars(thumbs)
    if callable(getattr(thumbs, name)) and getattr(getattr(thumbs, name), "__module__", "") == thumbs.__name__
)


def test_the_thumbnail_module_offers_the_plots_the_mosaics_use():
    used = {draw.__name__ for _, _, draw in g11_readme.ENGINES} | {
        draw.__name__ for _, _, draw in g11_readme.NOTEBOOKS
    }
    assert used <= set(THUMBNAILS) - {"bare"} and len(g11_readme.ENGINES) == 8
    assert set(THUMBNAILS) - {"bare"} == used, "no thumbnail is left unused"


@pytest.mark.parametrize("name", [name for name in THUMBNAILS if name != "bare"])
def test_each_thumbnail_draws_something_and_can_be_stripped(name):
    fig, ax = plt.subplots()
    getattr(thumbs, name)(ax)
    drawn = len(ax.lines) + len(ax.collections) + len(ax.patches) + len(ax.images)
    thumbs.bare(ax)
    ticks = len(ax.get_xticks()) + len(ax.get_yticks())
    plt.close(fig)
    assert drawn > 0 and ticks == 0


def test_hero_light_uses_the_light_surface_and_the_wordmark():
    fig = g11_readme.hero_light()
    face = fig.get_facecolor()
    text = _all_text(fig)
    plt.close(fig)
    assert face[:3] == pytest.approx(tuple(int(palette.PAPER[i : i + 2], 16) / 255 for i in (1, 3, 5)))
    assert "Amplituhedron" in text and "A laboratory for positive geometry" in text


def test_stats_strip_shows_the_five_counts():
    fig = g11_readme.stats_strip()
    text = _all_text(fig)
    plt.close(fig)
    counts = overview.repository_counts()
    assert f"{counts['modules']}" in text and "22" in text and str(counts["figures"]) in text
    assert f"of {counts['features in the catalogue']} catalogue features" in text
    assert [label in text for label in ("public modules", "test functions", "gallery figures")] == [True] * 3


def test_engines_grid_and_mosaic_have_one_panel_for_each_entry():
    titles = []
    for function, entries in ((g11_readme.engines_grid, 8), (g11_readme.notebook_mosaic, 12)):
        fig = function()
        panels = [ax for ax in fig.axes if ax.lines or ax.collections or ax.images or ax.patches]
        text = _all_text(fig)
        titles.append(fig.texts[0].get_text())
        plt.close(fig)
        assert len(panels) == entries
        assert all(not ax.get_xticks().size and not ax.get_yticks().size for ax in panels)
    assert "17" in text and "Cluster algebras" in text
    assert titles == [
        "8 engines, each drawing its own result",
        "12 of the 22 research notebooks, one plot each",
    ]


def test_palette_strip_names_every_brand_colour_with_its_code():
    fig = g11_readme.palette_strip()
    text = _all_text(fig)
    patches = [patch for ax in fig.axes for patch in ax.patches]
    swatches = [patch for patch in patches if patch.get_width() == pytest.approx(0.8)]
    plt.close(fig)
    assert len(swatches) == 11 + 6 + 6 + 5 + 5
    for name in ("ABYSS", "COBALT", "VERMILION", "PAPER"):
        assert name.capitalize() in text and getattr(palette, name).upper() in text
    assert all(colour.upper() in text for colour in palette.CATEGORICAL_DARK + palette.SEQUENTIAL)
    assert len(palette.DIVERGING) == 5
