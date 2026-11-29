"""Registry of named figures, rendering to PNG files and a manifest with accessible descriptions."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from amplituhedron._autoload import iter_module_files
from amplituhedron.core.errors import ValidationError

__all__ = [
    "CANVAS_GID",
    "FigureSpec",
    "figure",
    "registered_figures",
    "render",
    "render_all",
    "save_figure",
    "unregister",
]

CANVAS_GID = "amplituhedron-canvas"

_REGISTRY: dict[str, FigureSpec] = {}


@dataclass(frozen=True)
class FigureSpec:
    """A registered figure: its identifier, text for readers, the producing function and its module."""

    id: str
    title: str
    caption: str
    alt: str
    func: Callable[[], Figure]
    module: str


def figure(
    id: str, title: str, caption: str, alt: str
) -> Callable[[Callable[[], Figure]], Callable[[], Figure]]:
    """Decorator that registers a zero-argument function returning a Figure under a unique identifier.

    Raises
    ------
    ValidationError
        If the identifier is already registered.

    Examples
    --------
    >>> @figure("doc-example-figure", "Example", "A caption.", "Alt text.")
    ... def _make():
    ...     fig, _ = plt.subplots()
    ...     return fig
    >>> unregister("doc-example-figure")
    """

    def decorate(func: Callable[[], Figure]) -> Callable[[], Figure]:
        if id in _REGISTRY:
            raise ValidationError(f"a figure with the id {id!r} is already registered")
        _REGISTRY[id] = FigureSpec(id, title, caption, alt, func, func.__module__)
        return func

    return decorate


def unregister(id: str) -> None:
    """Remove a registered figure (used for temporary registrations)."""
    if id not in _REGISTRY:
        raise ValidationError(f"no figure with the id {id!r} is registered")
    del _REGISTRY[id]


def registered_figures() -> dict[str, FigureSpec]:
    """All registered figures, after importing every module of ``amplituhedron.viz.gallery``."""
    import amplituhedron.viz.gallery as gallery

    for path in iter_module_files(Path(gallery.__file__).parent):
        importlib.import_module(f"{gallery.__name__}.{path.stem}")
    return dict(sorted(_REGISTRY.items()))


def save_figure(fig: Figure, path: Path, dpi: int = 200) -> tuple[int, int]:
    """Write a figure as PNG, close it and return the pixel ``(width, height)``.

    The bounding box is tight, except for a figure whose group id is :data:`CANVAS_GID`: such a figure is
    a designed canvas and is saved at exactly its own size, with no padding.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> with tempfile.TemporaryDirectory() as d:
    ...     fig, _ = plt.subplots(figsize=(2, 2))
    ...     width, height = save_figure(fig, pathlib.Path(d) / "a.png", dpi=50)
    ...     width > 0 and height > 0
    True
    """
    if fig.get_gid() == CANVAS_GID:
        fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    else:
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    pixels = mpimg.imread(path)
    height, width = pixels.shape[:2]
    return int(width), int(height)


def render(id: str, out_dir: Path, dpi: int = 200) -> dict[str, Any]:
    """Render one registered figure into ``out_dir`` and return its manifest entry."""
    registry = registered_figures()
    if id not in registry:
        raise ValidationError(f"no figure with the id {id!r} is registered")
    spec = registry[id]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{spec.id}.png"
    width, height = save_figure(spec.func(), target, dpi)
    entry = asdict(spec)
    entry.pop("func")
    entry.update({"file": target.name, "width": width, "height": height})
    return entry


def render_all(out_dir: Path, only: Iterable[str] | None = None, dpi: int = 200) -> list[dict[str, Any]]:
    """Render every registered figure (or those named in ``only``) and write ``manifest.json``.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> with tempfile.TemporaryDirectory() as d:
    ...     render_all(pathlib.Path(d), only=[])
    []
    """
    registry = registered_figures()
    chosen = sorted(registry) if only is None else list(only)
    unknown = [name for name in chosen if name not in registry]
    if unknown:
        raise ValidationError(f"unknown figure ids: {unknown}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = [render(name, out_dir, dpi) for name in chosen]
    (out_dir / "manifest.json").write_text(
        json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return entries
