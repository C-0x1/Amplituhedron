"""Display helper and file export for static (matplotlib) and interactive (plotly) figures."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import plotly.graph_objects as go
from matplotlib.figure import Figure

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError

__all__ = ["export_all", "export_figure", "figure_metadata", "show"]
__features__ = ()

MATPLOTLIB_FORMATS = ("png", "svg", "pdf")
PLOTLY_FORMATS = ("html", "json")


def show(static: Callable[[], Any], interactive: Callable[[], Any]) -> Any:
    """Return the static figure when the configuration asks for static output, else the interactive one.

    Parameters
    ----------
    static
        Builder of the matplotlib figure.
    interactive
        Builder of the plotly figure.

    Examples
    --------
    >>> from amplituhedron.core.configuration import override
    >>> with override(static=True):
    ...     type(show(lambda: "static", lambda: "interactive"))
    <class 'str'>
    >>> show(lambda: "static", lambda: "interactive") in ("static", "interactive")
    True
    """
    builder = static if get_config().static else interactive
    return builder()


def _kind(fig: Any) -> str:
    if isinstance(fig, Figure):
        return "matplotlib"
    if isinstance(fig, go.Figure):
        return "plotly"
    raise ValidationError("only matplotlib and plotly figures can be exported")


def export_figure(fig: Any, path: str | Path) -> Path:
    """Write a figure to ``path``; the suffix chooses the format.

    Matplotlib figures are written as PNG, SVG or PDF.  SVG output carries no creation date and uses a
    fixed hash salt, so repeated SVG exports are byte-identical; PDF output is not guaranteed to be.
    Plotly figures are written as a self-contained HTML page or as JSON.

    Parameters
    ----------
    fig
        A matplotlib :class:`~matplotlib.figure.Figure` or a plotly ``Figure``.
    path
        Destination file; its suffix must suit the figure kind.

    Returns
    -------
    Path
        The file written.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import matplotlib.pyplot as plt
    >>> with tempfile.TemporaryDirectory() as d:
    ...     fig, ax = plt.subplots()
    ...     _ = ax.plot([0.0, 0.5, 1.0], [0.0, 0.25, 1.0])
    ...     out = export_figure(fig, pathlib.Path(d) / "curve.svg")
    ...     plt.close(fig)
    ...     out.stat().st_size > 0
    True
    """
    kind = _kind(fig)
    target = Path(path)
    suffix = target.suffix.lower().lstrip(".")
    target.parent.mkdir(parents=True, exist_ok=True)
    if kind == "matplotlib":
        if suffix not in MATPLOTLIB_FORMATS:
            raise ValidationError(f"a matplotlib figure exports to {MATPLOTLIB_FORMATS}, not {suffix!r}")
        metadata = {"Date": None} if suffix in ("svg", "pdf") else None
        with plt.rc_context({"svg.hashsalt": "amplituhedron"}):
            fig.savefig(target, format=suffix, bbox_inches="tight", metadata=metadata)
    else:
        if suffix not in PLOTLY_FORMATS:
            raise ValidationError(f"a plotly figure exports to {PLOTLY_FORMATS}, not {suffix!r}")
        if suffix == "html":
            fig.write_html(target, include_plotlyjs=True, full_html=True)
        else:
            fig.write_json(target)
    return target


def export_all(
    figs: Mapping[str, Any], folder: str | Path, formats: Sequence[str] = ("png", "svg")
) -> list[Path]:
    """Export every named figure in every requested format that suits its kind.

    Formats that do not suit a figure are skipped for that figure; a figure that receives no format
    at all is refused.

    Parameters
    ----------
    figs
        Mapping from file stem to figure.
    folder
        Destination directory, created when missing.
    formats
        Requested suffixes, for example ``("png", "html")``.

    Returns
    -------
    list of Path
        The files written, in the order of ``figs`` and ``formats``.

    Examples
    --------
    >>> import tempfile
    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> _ = ax.plot([0.0, 1.0], [0.0, 1.0])
    >>> with tempfile.TemporaryDirectory() as d:
    ...     written = export_all({"curve": fig}, d, ("png", "svg"))
    ...     names = sorted(p.name for p in written)
    >>> plt.close(fig)
    >>> names
    ['curve.png', 'curve.svg']
    """
    if not formats:
        raise ValidationError("at least one export format is required")
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for stem, fig in figs.items():
        suited = MATPLOTLIB_FORMATS if _kind(fig) == "matplotlib" else PLOTLY_FORMATS
        chosen = [f for f in formats if f.lower().lstrip(".") in suited]
        if not chosen:
            raise ValidationError(f"no requested format suits the figure {stem!r}")
        for fmt in chosen:
            written.append(export_figure(fig, out / f"{stem}.{fmt.lower().lstrip('.')}"))
    return written


def figure_metadata(fig: Any) -> dict[str, Any]:
    """Title, size and content summary of a figure, as plain JSON-ready values.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> meta = figure_metadata(fig)
    >>> plt.close(fig)
    >>> meta["kind"], meta["axes"]
    ('matplotlib', 1)
    """
    kind = _kind(fig)
    if kind == "matplotlib":
        width, height = (float(v) for v in fig.get_size_inches())
        axes = list(fig.axes)
        title = fig.get_suptitle() or (axes[0].get_title() if axes else "")
        return {
            "kind": kind,
            "title": title,
            "size_inches": [width, height],
            "axes": len(axes),
            "lines": sum(len(ax.lines) for ax in axes),
            "collections": sum(len(ax.collections) for ax in axes),
            "patches": sum(len(ax.patches) for ax in axes),
        }
    layout = fig.layout
    title_text = layout.title.text if layout.title.text is not None else ""
    return {
        "kind": kind,
        "title": str(title_text),
        "size_pixels": [layout.width, layout.height],
        "traces": [{"type": trace.type, "name": trace.name or ""} for trace in fig.data],
    }
