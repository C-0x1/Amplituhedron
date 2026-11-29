"""Display helper and file export for matplotlib and plotly figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pytest

from amplituhedron.core.configuration import override
from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.export import export_all, export_figure, figure_metadata, show


@pytest.fixture
def mpl_figure():
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
    ax.set_title("Parabola sample")
    yield fig
    plt.close(fig)


@pytest.fixture
def plotly_figure():
    fig = go.Figure(go.Scatter(x=[0.0, 1.0], y=[1.0, 0.0], name="line"))
    fig.update_layout(title_text="Descending sample", width=400, height=300)
    return fig


def test_export_matplotlib_writes_png_and_svg(tmp_path, mpl_figure):
    png = export_figure(mpl_figure, tmp_path / "a.png")
    svg = export_figure(mpl_figure, tmp_path / "a.svg")
    assert png.stat().st_size > 0 and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert svg.stat().st_size > 0 and b"<svg" in svg.read_bytes()


def test_export_svg_is_reproducible(tmp_path, mpl_figure):
    first = export_figure(mpl_figure, tmp_path / "one.svg").read_bytes()
    second = export_figure(mpl_figure, tmp_path / "two.svg").read_bytes()
    assert first == second


def test_export_plotly_writes_html_and_json(tmp_path, plotly_figure):
    html = export_figure(plotly_figure, tmp_path / "p.html")
    js = export_figure(plotly_figure, tmp_path / "p.json")
    assert html.stat().st_size > 0 and b"<html" in html.read_bytes().lower()
    assert js.stat().st_size > 0 and b"Descending sample" in js.read_bytes()


def test_suffix_must_suit_the_figure_kind(tmp_path, mpl_figure, plotly_figure):
    with pytest.raises(ValidationError, match="exports to"):
        export_figure(mpl_figure, tmp_path / "bad.html")
    with pytest.raises(ValidationError, match="exports to"):
        export_figure(plotly_figure, tmp_path / "bad.png")


def test_unknown_object_is_refused(tmp_path):
    with pytest.raises(ValidationError, match="only matplotlib and plotly"):
        export_figure("not a figure", tmp_path / "x.png")


def test_export_all_skips_unsuited_formats(tmp_path, mpl_figure, plotly_figure):
    written = export_all({"curve": mpl_figure, "interactive": plotly_figure}, tmp_path, ("png", "html"))
    names = sorted(p.name for p in written)
    assert names == ["curve.png", "interactive.html"]
    assert all(p.stat().st_size > 0 for p in written)


def test_export_all_refuses_empty_format_list_and_unsuitable_figures(tmp_path, mpl_figure):
    with pytest.raises(ValidationError, match="at least one"):
        export_all({"c": mpl_figure}, tmp_path, ())
    with pytest.raises(ValidationError, match="no requested format"):
        export_all({"c": mpl_figure}, tmp_path, ("html",))


def test_figure_metadata_for_both_kinds(mpl_figure, plotly_figure):
    meta = figure_metadata(mpl_figure)
    assert meta["kind"] == "matplotlib"
    assert meta["title"] == "Parabola sample"
    assert meta["axes"] == 1 and meta["lines"] == 1
    assert meta["size_inches"] == pytest.approx([4.0, 3.0])
    plotly_meta = figure_metadata(plotly_figure)
    assert plotly_meta["kind"] == "plotly"
    assert plotly_meta["title"] == "Descending sample"
    assert plotly_meta["size_pixels"] == [400, 300]
    assert plotly_meta["traces"] == [{"type": "scatter", "name": "line"}]


def test_show_chooses_static_or_interactive_by_configuration():
    static = lambda: "static"  # noqa: E731
    interactive = lambda: "interactive"  # noqa: E731
    with override(static=True):
        assert show(static, interactive) == "static"
    with override(static=False):
        assert show(static, interactive) == "interactive"
