"""Widget groups of the research dashboard: mathematics, visualisation, research actions and status.

Every group is a dataclass of ipywidgets with a ``box`` that lays them out.  The mathematics group
refuses parameter changes that break ``n >= k + m``: the widget returns to its previous value and
the reason is written to the status bar.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import ipywidgets as widgets

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import available_tasks
from amplituhedron.viz.palette import COBALT, INK, PAPER, VERMILION

__all__ = [
    "MathControls",
    "ResearchControls",
    "StatusBar",
    "VizControls",
    "math_controls",
    "read_params",
    "research_controls",
    "status_bar",
    "viz_controls",
]

OK_GREEN = "#0B7A53"  # reserved for the "ok" status; not used for data series
LEVEL_COLOURS = {"info": INK, "ok": OK_GREEN, "error": VERMILION}
PROJECTIONS = ("coordinates", "principal components", "random directions")
VIEWS = ("cloud", "matrix", "minors", "cells")
BOUNDARIES = ("interior only", "interior and codimension-1 cells")
ACTIONS = ("start", "pause", "resume", "export", "compare", "validate", "report")
DASHBOARD_TASKS = ("sample_positivity", "cell_census", "form_independence")


@dataclass
class StatusBar:
    """One line of feedback under the controls.

    ``message`` and ``level`` (``info``, ``ok`` or ``error``) always hold what is displayed.
    """

    label: widgets.HTML
    box: widgets.Box
    message: str = ""
    level: str = "info"

    def set(self, message: str, level: str = "info") -> None:
        """Show ``message`` in the colour of ``level``."""
        if level not in LEVEL_COLOURS:
            raise ValidationError(f"unknown status level {level!r}; choose from {sorted(LEVEL_COLOURS)}")
        self.message, self.level = message, level
        weight = "600" if level == "error" else "400"
        self.label.value = (
            f'<span style="color:{LEVEL_COLOURS[level]};font-weight:{weight}">{html.escape(message)}</span>'
        )


def status_bar() -> StatusBar:
    """An empty status bar.

    Examples
    --------
    >>> bar = status_bar()
    >>> bar.set("ready", "ok")
    >>> bar.message, "ready" in bar.label.value
    ('ready', True)
    """
    label = widgets.HTML()
    layout = widgets.Layout(border=f"1px solid {COBALT}", padding="2px 8px", min_height="28px")
    bar = StatusBar(label, widgets.HBox([label], layout=layout))
    bar.set("Ready.")
    return bar


@dataclass
class MathControls:
    """Sliders and fields for the mathematical parameters; ``valid`` is the last accepted ``(k, n, m)``."""

    k: widgets.IntSlider
    n: widgets.IntSlider
    m: widgets.IntSlider
    precision: widgets.BoundedIntText
    count: widgets.IntSlider
    seed: widgets.BoundedIntText
    mode: widgets.ToggleButtons
    data: widgets.Dropdown
    box: widgets.Box
    valid: dict[str, int] = field(default_factory=dict)
    listeners: list[Callable[[], None]] = field(default_factory=list)

    def on_change(self, listener: Callable[[], None]) -> None:
        """Call ``listener()`` after every accepted change of a control of this group."""
        self.listeners.append(listener)


def math_controls(status: StatusBar | None = None, k: int = 2, n: int = 6, m: int = 2) -> MathControls:
    """The mathematics group, starting from valid parameters ``n >= k + m``.

    Parameters
    ----------
    status
        Status bar that receives the reason when a change is rejected.
    k, n, m
        Initial parameters.

    Examples
    --------
    >>> bar = status_bar()
    >>> controls = math_controls(bar, k=2, n=6, m=2)
    >>> controls.k.value = 4
    >>> controls.k.value, controls.valid
    (4, {'k': 4, 'n': 6, 'm': 2})
    >>> controls.m.value = 3  # would need n >= 7
    >>> controls.m.value, bar.level
    (2, 'error')
    """
    if n < k + m:
        raise ValidationError(f"need n >= k + m, got n={n}, k={k}, m={m}")
    wide = {"description_width": "110px"}
    slider = {"continuous_update": False, "style": wide}
    controls = MathControls(
        k=widgets.IntSlider(value=k, min=1, max=4, description="k (planes)", **slider),
        n=widgets.IntSlider(value=n, min=2, max=10, description="n (points)", **slider),
        m=widgets.IntSlider(value=m, min=1, max=4, description="m", **slider),
        precision=widgets.BoundedIntText(
            value=50, min=15, max=1000, description="precision digits", style=wide
        ),
        count=widgets.IntSlider(value=150, min=1, max=2000, description="samples", **slider),
        seed=widgets.BoundedIntText(value=12345, min=0, max=2**31 - 1, description="seed", style=wide),
        mode=widgets.ToggleButtons(
            options=["exact", "numeric"], value="exact", description="mode", style=wide
        ),
        data=widgets.Dropdown(
            options=["moment", "cauchy"], value="moment", description="external data", style=wide
        ),
        box=widgets.VBox(),
        valid={"k": k, "n": n, "m": m},
    )
    triple = {"k": controls.k, "n": controls.n, "m": controls.m}
    everything = [
        *triple.values(),
        controls.precision,
        controls.count,
        controls.seed,
        controls.mode,
        controls.data,
    ]
    controls.box.children = (widgets.HTML("<b>Mathematics</b>"), *everything)
    reverting = [False]

    def handle(change: Any) -> None:
        if reverting[0]:
            return
        if change["owner"] in triple.values():
            now = {name: widget.value for name, widget in triple.items()}
            if now["n"] < now["k"] + now["m"]:
                reverting[0] = True
                try:
                    change["owner"].value = change["old"]
                finally:
                    reverting[0] = False
                if status is not None:
                    asked = f"n = {now['n']}, k = {now['k']}, m = {now['m']}"
                    kept = "n = {n}, k = {k}, m = {m}".format(**controls.valid)
                    status.set(f"Rejected: n >= k + m is required, but {asked}. Kept {kept}.", "error")
                return
            controls.valid.update(now)
            if status is not None:
                status.set(f"Parameters: n = {now['n']}, k = {now['k']}, m = {now['m']}.", "ok")
        for listener in list(controls.listeners):
            listener()

    for widget in everything:
        widget.observe(handle, names="value")
    return controls


def read_params(controls: MathControls) -> dict[str, Any]:
    """The current values of the mathematics group as a plain dictionary.

    Examples
    --------
    >>> params = read_params(math_controls(k=1, n=5, m=2))
    >>> params["n"], params["k"], params["m"], params["mode"], params["data"]
    (5, 1, 2, 'exact', 'moment')
    """
    return {
        "n": int(controls.n.value),
        "k": int(controls.k.value),
        "m": int(controls.m.value),
        "precision_digits": int(controls.precision.value),
        "count": int(controls.count.value),
        "seed": int(controls.seed.value),
        "mode": str(controls.mode.value),
        "data": str(controls.data.value),
    }


@dataclass
class VizControls:
    """What to draw: the view, the projection, its dimension and the boundary overlay."""

    view: widgets.ToggleButtons
    projection: widgets.Dropdown
    dimensions: widgets.ToggleButtons
    boundary: widgets.Dropdown
    box: widgets.Box


def viz_controls() -> VizControls:
    """The visualisation group.

    Examples
    --------
    >>> controls = viz_controls()
    >>> controls.view.value, controls.dimensions.value
    ('cloud', '3D')
    """
    wide = {"description_width": "80px"}
    controls = VizControls(
        view=widgets.ToggleButtons(options=list(VIEWS), value="cloud", description="view", style=wide),
        projection=widgets.Dropdown(options=list(PROJECTIONS), description="projection", style=wide),
        dimensions=widgets.ToggleButtons(options=["2D", "3D"], value="3D", description="plot", style=wide),
        boundary=widgets.Dropdown(options=list(BOUNDARIES), description="show", style=wide),
        box=widgets.VBox(),
    )
    controls.box.children = (
        widgets.HTML("<b>Visualisation</b>"),
        controls.view,
        controls.projection,
        controls.dimensions,
        controls.boundary,
    )
    return controls


@dataclass
class ResearchControls:
    """The experiment chooser and the action buttons."""

    task: widgets.Dropdown
    start: widgets.Button
    pause: widgets.Button
    resume: widgets.Button
    export: widgets.Button
    compare: widgets.Button
    validate: widgets.Button
    report: widgets.Button
    box: widgets.Box

    def buttons(self) -> dict[str, widgets.Button]:
        """The action buttons by lower-case name, in display order."""
        return {name: getattr(self, name) for name in ACTIONS}


def research_controls() -> ResearchControls:
    """The research group: Start, Pause, Resume, Export, Compare, Validate and Report.

    Examples
    --------
    >>> [button.description for button in research_controls().buttons().values()]
    ['Start', 'Pause', 'Resume', 'Export', 'Compare', 'Validate', 'Report']
    """
    tasks = [name for name in DASHBOARD_TASKS if name in available_tasks()]
    buttons = {name: widgets.Button(description=name.capitalize()) for name in ACTIONS}
    buttons["start"].style.button_color = COBALT
    buttons["start"].style.text_color = PAPER
    controls = ResearchControls(
        task=widgets.Dropdown(options=tasks, description="experiment", style={"description_width": "80px"}),
        box=widgets.VBox(),
        **buttons,
    )
    first, second = list(buttons.values())[:3], list(buttons.values())[3:]
    controls.box.children = (
        widgets.HTML("<b>Research</b>"),
        controls.task,
        widgets.HBox(first),
        widgets.HBox(second),
    )
    return controls
