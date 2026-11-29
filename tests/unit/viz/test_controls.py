"""Widget groups of the dashboard: construction, validation of (k, n, m) and reading values."""

from __future__ import annotations

import ipywidgets as widgets
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.controls import (
    MathControls,
    ResearchControls,
    StatusBar,
    VizControls,
    math_controls,
    read_params,
    research_controls,
    status_bar,
    viz_controls,
)


def test_groups_are_dataclasses_of_widgets_with_a_box():
    groups = (math_controls(), viz_controls(), research_controls(), status_bar())
    assert [type(g) for g in groups] == [MathControls, VizControls, ResearchControls, StatusBar]
    for group in groups:
        assert isinstance(group.box, widgets.Box)
    math = groups[0]
    assert isinstance(math.k, widgets.IntSlider) and isinstance(math.mode, widgets.ToggleButtons)
    assert list(math.mode.options) == ["exact", "numeric"]
    assert list(math.data.options) == ["moment", "cauchy"]


def test_invalid_change_is_reverted_with_a_visible_message():
    bar = status_bar()
    controls = math_controls(bar, k=2, n=6, m=2)
    controls.k.value = 4
    assert controls.valid == {"k": 4, "n": 6, "m": 2} and bar.level == "ok"
    controls.m.value = 3  # n = 6 < 4 + 3
    assert controls.m.value == 2 and controls.valid == {"k": 4, "n": 6, "m": 2}
    assert bar.level == "error"
    assert "n >= k + m" in bar.message and "Kept n = 6, k = 4, m = 2" in bar.message
    assert "n &gt;= k + m" in bar.label.value  # the message is escaped in the HTML label
    controls.n.value = 5  # also rejected
    assert controls.n.value == 6 and bar.level == "error"
    controls.n.value = 8
    assert controls.valid["n"] == 8 and bar.level == "ok"


def test_listeners_hear_accepted_changes_only():
    controls = math_controls(status_bar(), k=2, n=6, m=2)
    heard = []
    controls.on_change(lambda: heard.append(read_params(controls)["k"]))
    controls.k.value = 3
    controls.m.value = 4  # rejected: 6 < 3 + 4
    controls.count.value = 10
    controls.mode.value = "numeric"
    assert heard == [3, 3, 3]
    assert read_params(controls)["m"] == 2


def test_read_params_returns_plain_values():
    controls = math_controls(k=1, n=5, m=4)
    controls.seed.value = 7
    controls.precision.value = 80
    controls.data.value = "cauchy"
    assert read_params(controls) == {
        "n": 5,
        "k": 1,
        "m": 4,
        "precision_digits": 80,
        "count": 150,
        "seed": 7,
        "mode": "exact",
        "data": "cauchy",
    }


def test_initial_parameters_must_be_valid():
    with pytest.raises(ValidationError, match="n >= k \\+ m"):
        math_controls(k=3, n=4, m=2)


def test_works_without_a_status_bar():
    controls = math_controls(k=2, n=6, m=2)
    controls.m.value = 4
    controls.k.value = 3  # rejected silently: 6 < 3 + 4
    assert (controls.k.value, controls.m.value) == (2, 4)


def test_viz_and_research_groups():
    viz = viz_controls()
    assert list(viz.view.options) == ["cloud", "matrix", "minors", "cells"]
    assert list(viz.dimensions.options) == ["2D", "3D"]
    assert len(viz.projection.options) == 3 and len(viz.boundary.options) == 2
    research = research_controls()
    names = [button.description for button in research.buttons().values()]
    assert names == ["Start", "Pause", "Resume", "Export", "Compare", "Validate", "Report"]
    assert "cell_census" in research.task.options


def test_status_bar_levels():
    bar = status_bar()
    assert bar.message == "Ready." and bar.level == "info"
    bar.set("a < b", "ok")
    assert "a &lt; b" in bar.label.value
    with pytest.raises(ValidationError, match="unknown status level"):
        bar.set("x", "loud")
