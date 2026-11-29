"""Shared checks for the gallery modules, offered to the tests as the ``checks`` fixture."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from amplituhedron.viz._common import PROJECTION_NOTE
from amplituhedron.viz.figures import CANVAS_GID, registered_figures, render

FIGURES = Path(__file__).resolve().parents[4] / "docs" / "_static" / "figures"
WIDE, SQUARE = (12.0, 6.75), (7.0, 7.0)


def specs_of(module) -> dict:
    """The registered figures that belong to a gallery module, by id."""
    return {id: spec for id, spec in registered_figures().items() if spec.module == module.__name__}


def check_registration(module, ids: list[str]) -> None:
    """Exactly the expected figures are registered, exported and described by distinct texts."""
    specs = specs_of(module)
    assert sorted(specs) == sorted(ids)
    assert sorted(module.__all__) == sorted(ids)
    for id, spec in specs.items():
        assert spec.func is getattr(module, id)
        assert spec.title.strip() and spec.caption.strip() and spec.alt.strip()
        assert spec.alt.strip().endswith(".") and spec.alt.count(". ") == 0, "the alt text is one sentence"
    for field in ("title", "caption", "alt"):
        values = [getattr(spec, field) for spec in specs.values()]
        assert len(set(values)) == len(values), f"{field} texts must be unique"
    everything = registered_figures()
    assert len({spec.title for spec in everything.values()}) == len(everything), "titles are unique overall"


def check_figure(module, id: str, projected: bool = False, size=None, text: bool = True) -> None:
    """A figure function returns a designed canvas of a standard size, with a takeaway title.

    ``size`` names the canvas of a strip that is deliberately not of a standard size, and ``text=False``
    is for a purely decorative figure that carries no words.
    """
    fig = getattr(module, id)()
    try:
        assert isinstance(fig, Figure)
        assert fig.get_gid() == CANVAS_GID
        assert tuple(fig.get_size_inches()) in ((WIDE, SQUARE) if size is None else (size,))
        texts = [text.get_text() for text in fig.texts]
        assert any(entry.strip() for entry in texts) is text, "a canvas carries its title as figure text"
        if projected:
            assert any(PROJECTION_NOTE.split(":")[0] in text for text in texts), (
                "projections carry the disclaimer"
            )
    finally:
        plt.close(fig)


def check_rendering(module, ids: list[str], out_dir: Path) -> None:
    """Rendered files exist, are wider than 1200 px and larger than 10 kB; so are the committed ones.

    Wide canvases are rendered at a reduced resolution to keep the tests quick; a square canvas is only
    7 inches wide, so it is rendered at the resolution of the committed files.
    """
    for id in ids:
        entry = render(id, out_dir, dpi=110)
        if entry["width"] == entry["height"]:
            entry = render(id, out_dir, dpi=200)
        target = out_dir / entry["file"]
        assert target.is_file() and entry["width"] > 1200 and target.stat().st_size > 10_000
        committed = FIGURES / f"{id}.png"
        assert committed.is_file(), (
            f"run python scripts/make_figures.py --only {module.__name__.rsplit('.', 1)[-1]}"
        )
        assert committed.stat().st_size > 10_000
        assert mpimg.imread(committed).shape[1] > 1200


@pytest.fixture(scope="session")
def checks() -> SimpleNamespace:
    """The shared checks: registration, single figures, rendering, and the folder of committed files."""
    return SimpleNamespace(
        registration=check_registration, figure=check_figure, rendering=check_rendering, FIGURES=FIGURES
    )
