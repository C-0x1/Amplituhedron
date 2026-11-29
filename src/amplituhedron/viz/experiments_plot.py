"""Drawings for experiments: parameter sweeps, convergence, scaling, benchmarks and histograms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz._common import axes_for, result, style
from amplituhedron.viz.palette import COBALT, MUTED, TEXT, VERMILION, series_color

__all__ = [
    "plot_benchmark_comparison",
    "plot_convergence",
    "plot_histogram",
    "plot_scaling",
    "plot_sweep",
]


def plot_sweep(
    rows: Sequence[Mapping[str, Any]], x: str, y: str, series: str | None = None, ax: Axes | None = None
) -> Figure | Axes:
    """Lines of ``y`` against ``x`` for each value of the ``series`` column, in categorical colours.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_sweep([{"n": 1, "v": 2}, {"n": 2, "v": 3}], "n", "v")
    >>> len(fig.axes[0].lines)
    1
    """
    if not rows:
        raise ValidationError("the sweep has no rows")
    fig, axes = axes_for(ax)
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        key = "all" if series is None else str(row[series])
        groups.setdefault(key, []).append(row)
    for index, (key, members) in enumerate(groups.items()):
        members = sorted(members, key=lambda r: r[x])
        axes.plot(
            [r[x] for r in members],
            [r[y] for r in members],
            marker="o",
            markersize=4,
            color=series_color(index),
            label=key,
        )
    if len(groups) > 1:
        axes.legend(frameon=False)
    axes.set_xlabel(x)
    axes.set_ylabel(y)
    style(axes)
    return result(fig, axes, ax)


def plot_convergence(rows: Sequence[Mapping[str, Any]], ax: Axes | None = None) -> Figure | Axes:
    """Error against working digits on a logarithmic error axis.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_convergence([{"digits": 10, "rel_error": 1e-5}, {"digits": 20, "rel_error": 1e-15}])
    >>> fig.axes[0].get_yscale()
    'log'
    """
    if not rows:
        raise ValidationError("there are no convergence rows")
    fig, axes = axes_for(ax)
    digits = [r["digits"] for r in rows]
    errors = [max(float(r["rel_error"]), 1e-300) for r in rows]
    axes.semilogy(digits, errors, marker="o", color=COBALT, markersize=4)
    axes.set_xlabel("working digits")
    axes.set_ylabel("relative error")
    style(axes)
    return result(fig, axes, ax)


def plot_scaling(
    sizes: Sequence[float], times: Sequence[float], exponent: float | None = None, ax: Axes | None = None
) -> Figure | Axes:
    """Wall time against size on log-log axes, with the fitted power law when an exponent is given.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_scaling([10, 20, 40], [1.0, 4.0, 16.0], exponent=2.0)
    >>> len(fig.axes[0].lines)
    2
    """
    if len(sizes) != len(times) or len(sizes) < 2:
        raise ValidationError("need at least two (size, time) pairs")
    fig, axes = axes_for(ax)
    axes.loglog(sizes, times, marker="o", linestyle="none", color=COBALT, markersize=5, label="measured")
    if exponent is not None:
        s = np.asarray(sizes, dtype=float)
        anchor = float(times[0]) / float(s[0]) ** exponent
        axes.loglog(s, anchor * s**exponent, color=VERMILION, linewidth=1.2, label=f"slope {exponent:g}")
        axes.legend(frameon=False)
    axes.set_xlabel("size")
    axes.set_ylabel("time (s)")
    style(axes)
    return result(fig, axes, ax)


def plot_benchmark_comparison(rows: Mapping[str, float], ax: Axes | None = None) -> Figure | Axes:
    """Thin horizontal bars for each benchmark, each with a direct label giving its value.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_benchmark_comparison({"numpy": 0.5, "thread": 0.2})
    >>> [t.get_text() for t in fig.axes[0].texts]
    ['0.5', '0.2']
    """
    if not rows:
        raise ValidationError("there are no benchmarks to compare")
    fig, axes = axes_for(ax, size=(6.0, 1.0 + 0.5 * len(rows)))
    names = list(rows)
    values = [float(rows[name]) for name in names]
    positions = np.arange(len(names))
    axes.barh(positions, values, height=0.35, color=COBALT)
    for position, value in zip(positions, values, strict=True):
        axes.text(value, float(position), f"{value:g}", va="center", ha="left", color=TEXT, fontsize=9)
    axes.set_yticks(positions, labels=names)
    axes.set_xlabel("time (s)")
    axes.invert_yaxis()
    style(axes)
    axes.grid(axis="y", visible=False)
    return result(fig, axes, ax)


def plot_histogram(values: Sequence[float], bins: int = 20, ax: Axes | None = None) -> Figure | Axes:
    """Histogram of numeric values in the brand colour, with a muted outline.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_histogram([1.0, 2.0, 2.5, 3.0], bins=3)
    >>> len(fig.axes[0].patches)
    3
    """
    data = np.asarray(list(values), dtype=float)
    if data.size == 0:
        raise ValidationError("there are no values to histogram")
    fig, axes = axes_for(ax)
    axes.hist(data, bins=bins, color=COBALT, edgecolor=MUTED, linewidth=0.5)
    style(axes)
    return result(fig, axes, ax)
