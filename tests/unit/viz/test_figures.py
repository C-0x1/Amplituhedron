import json

import matplotlib.pyplot as plt
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.figures import figure, registered_figures, render, render_all, save_figure, unregister


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _simple_figure():
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([0, 1], [0, 1])
    return fig


def test_duplicate_identifier_is_rejected():
    figure("test-figure-one", "One", "Caption.", "Alt.")(_simple_figure)
    try:
        with pytest.raises(ValidationError):
            figure("test-figure-one", "Again", "Caption.", "Alt.")(_simple_figure)
    finally:
        unregister("test-figure-one")
    with pytest.raises(ValidationError):
        unregister("test-figure-one")


def test_render_all_writes_png_files_and_manifest(tmp_path):
    figure("test-figure-alpha", "Alpha", "First caption.", "First alt text.")(_simple_figure)
    figure("test-figure-beta", "Beta", "Second caption.", "Second alt text.")(_simple_figure)
    try:
        entries = render_all(tmp_path, only=["test-figure-alpha", "test-figure-beta"], dpi=200)
    finally:
        unregister("test-figure-alpha")
        unregister("test-figure-beta")
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert (
        [e["id"] for e in manifest] == [e["id"] for e in entries] == ["test-figure-alpha", "test-figure-beta"]
    )
    for entry in manifest:
        assert (tmp_path / entry["file"]).exists()
        assert entry["width"] >= 1200
        assert entry["alt"] and entry["caption"] and entry["title"] and entry["module"]


def test_render_single_figure_and_unknown_ids(tmp_path):
    figure("test-figure-gamma", "Gamma", "Caption.", "Alt.")(_simple_figure)
    try:
        entry = render("test-figure-gamma", tmp_path, dpi=100)
        assert entry["file"] == "test-figure-gamma.png"
        with pytest.raises(ValidationError):
            render("no-such-figure", tmp_path)
        with pytest.raises(ValidationError):
            render_all(tmp_path, only=["no-such-figure"])
    finally:
        unregister("test-figure-gamma")


def test_save_figure_closes_and_reports_pixels(tmp_path):
    fig = _simple_figure()
    width, height = save_figure(fig, tmp_path / "plain.png", dpi=50)
    assert width > 0 and height > 0
    assert plt.get_fignums() == []


def test_registry_imports_the_gallery_package():
    assert isinstance(registered_figures(), dict)


def test_a_designed_canvas_is_saved_at_exactly_its_own_size(tmp_path):
    from amplituhedron.viz.figures import CANVAS_GID

    fig, ax = plt.subplots(figsize=(3, 2))
    ax.text(0.5, 0.5, "content far from the edges")
    fig.set_gid(CANVAS_GID)
    assert save_figure(fig, tmp_path / "canvas.png", dpi=100) == (300, 200)
    loose, _ = plt.subplots(figsize=(3, 2))
    assert save_figure(loose, tmp_path / "loose.png", dpi=100) != (300, 200)
