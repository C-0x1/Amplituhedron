"""The sweep designer: a grid is checked in code and shrunk deterministically to fit the run budget."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.sweep_designer import SWEEP_PROMPT, design_sweep
from amplituhedron.core.errors import ValidationError

GOAL = "map how often random points are positive"


def _sweep(task: str = "sample_positivity", axes: list | None = None, name: str = "grid") -> str:
    return json.dumps({"task": task, "name": name, "parameters": {}, "axes": axes or []})


def _axis(name: str, values) -> dict:
    return {"name": name, "values": list(values)}


def test_a_grid_within_the_budget_is_kept_unchanged():
    axes = [_axis("k", [1, 2, 3]), _axis("n", [4, 5])]
    design = design_sweep(GOAL, {"max_runs": 10}, client=mock_client([_sweep(axes=axes)]))
    assert design["grid_size"] == 6
    assert design["runs"] == 6
    assert design["axes"] == {"k": [1, 2, 3], "n": [4, 5]}
    assert design["notes"] == []
    assert design["base_config"].task == "sample_positivity"
    assert design["base_config"].name == "grid"


def test_a_ten_by_ten_by_ten_grid_is_shrunk_to_one_hundred_runs_with_a_note_per_axis():
    ten = range(1, 11)
    axes = [_axis("k", ten), _axis("n", ten), _axis("count", ten)]
    design = design_sweep(GOAL, {"max_runs": 100}, client=mock_client([_sweep(axes=axes)]))
    assert design["grid_size"] == 1000
    assert design["runs"] == 100
    assert {name: len(values) for name, values in design["axes"].items()} == {"k": 4, "n": 5, "count": 5}
    assert design["axes"]["k"] == [1, 2, 3, 4]
    assert len(design["notes"]) == 3
    assert "'k' shortened from 10 to 4 values to fit max_runs=100" in design["notes"][0]


def test_the_shrinking_is_repeatable():
    ten = range(1, 11)
    axes = [_axis("k", ten), _axis("n", ten), _axis("count", ten)]
    first = design_sweep(GOAL, {"max_runs": 100}, client=mock_client([_sweep(axes=axes)]))
    second = design_sweep(GOAL, {"max_runs": 100}, client=mock_client([_sweep(axes=axes)]))
    assert first["axes"] == second["axes"]
    assert first["notes"] == second["notes"]


def test_the_limits_are_copied_into_the_base_configuration():
    design = design_sweep(
        GOAL,
        {"max_runs": 10, "max_seconds": 5},
        client=mock_client([_sweep(axes=[_axis("k", [1, 2])])]),
    )
    assert design["base_config"].limits == {"max_seconds": 5}


def test_the_registered_tasks_are_offered_to_the_model():
    client = mock_client([_sweep(axes=[_axis("k", [1])])])
    design_sweep(GOAL, {}, client=client)
    messages = client.responder.calls[-1]["messages"]
    text = next(m.content for m in reversed(messages) if m.role == "user")
    assert "sample_positivity [k, n, count]" in text
    assert SWEEP_PROMPT.name == "design-sweep"


def test_an_axis_naming_a_parameter_the_task_does_not_read_is_refused():
    with pytest.raises(ValidationError, match="does not read"):
        design_sweep(GOAL, {}, client=mock_client([_sweep(axes=[_axis("m", [1, 2])])]))


def test_a_repeated_axis_or_value_is_refused():
    with pytest.raises(ValidationError, match="given twice"):
        design_sweep(GOAL, {}, client=mock_client([_sweep(axes=[_axis("k", [1]), _axis("k", [2])])]))
    with pytest.raises(ValidationError, match="repeats a value"):
        design_sweep(GOAL, {}, client=mock_client([_sweep(axes=[_axis("k", [1, 1])])]))


def test_an_axis_with_a_non_scalar_value_is_refused():
    with pytest.raises(ValidationError, match="only numbers"):
        design_sweep(GOAL, {}, client=mock_client([_sweep(axes=[_axis("k", [[1, 2]])])]))


def test_a_sweep_without_axes_is_refused():
    with pytest.raises(ValidationError, match="at least one axis"):
        design_sweep(GOAL, {}, client=mock_client([_sweep(axes=[])]))


def test_an_unregistered_task_is_refused_through_the_base_configuration():
    with pytest.raises(ValidationError, match="no-such-task"):
        design_sweep(GOAL, {}, client=mock_client([_sweep(task="no-such-task", axes=[_axis("k", [1])])]))


@pytest.mark.parametrize(
    "limits",
    [{"max_cells": 5}, {"max_runs": 0}, {"max_runs": True}, {"max_runs": "many"}],
)
def test_an_unknown_or_invalid_limit_is_refused_before_the_model_is_called(limits):
    client = mock_client([])
    with pytest.raises(ValidationError):
        design_sweep(GOAL, limits, client=client)
    assert client.responder.calls == []


def test_an_empty_goal_is_refused():
    with pytest.raises(ValidationError):
        design_sweep("  ", {}, client=mock_client([]))
