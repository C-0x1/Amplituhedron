"""Sweep design: a model proposes a parameter grid, and the laboratory keeps it within the run budget.

The model names a registered task, a base configuration and the axes of a grid. The grid is checked in code:
each axis
must name a parameter that the task reads (for the built-in tasks), its values must be distinct, and the
grid size is
computed exactly. When the grid has more runs than ``limits["max_runs"]``, the first longest axis loses its
last value,
one value at a time, until the product fits. Every shortening is written into the notes, so a reduced design
is never
presented as the original one.

Examples
--------
>>> import json
>>> from amplituhedron.ai.mock import mock_client
>>> axes = [{"name": "k", "values": [1, 2, 3]}, {"name": "n", "values": [4, 5, 6, 7]}]
>>> reply = {"task": "sample_positivity", "name": "grid", "parameters": {"count": 5}, "axes": axes}
>>> design = design_sweep("sample positive points", {"max_runs": 6}, client=mock_client([json.dumps(reply)]))
>>> design["runs"], design["grid_size"]
(6, 12)
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.planner import PARAMETER_NAMES
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import LIMIT_KEYS, ExperimentConfig, available_tasks

__all__ = ["SWEEP_PROMPT", "SWEEP_SCHEMA", "design_sweep"]
__features__ = ("AI33",)

_FEATURE = "AI33"
_SCALARS = (bool, int, float, str)

SWEEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task": {"type": "string"},
        "name": {"type": "string"},
        "parameters": {"type": "object"},
        "axes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "values": {"type": "array"}},
                "required": ["name", "values"],
            },
        },
    },
    "required": ["task", "name", "parameters", "axes"],
}
"""The JSON Schema of the model's reply: one task, a base configuration and a list of axes."""

SWEEP_PROMPT = register_prompt(
    PromptTemplate(
        "design-sweep",
        "1",
        "Design a parameter sweep for the goal below. Use one of these registered tasks, with the parameter "
        "names "
        "in brackets: {{tasks}}. Name each axis after a parameter the task reads, give its values as a list "
        "of "
        "distinct numbers, and keep the other parameters in the base parameters. Reply with JSON.\n\nGoal: "
        "{{goal}}",
    )
)
"""The prompt template of :func:`design_sweep`."""


def design_sweep(
    goal: str, limits: Mapping[str, Any], client: SupportsComplete | None = None
) -> dict[str, Any]:
    """Design a parameter grid for a goal, within the run budget given by the limits.

    Parameters
    ----------
    goal
        The question the sweep should help answer, in plain words.
    limits
        ``max_runs`` (an integer of at least 1) bounds the number of runs; ``max_seconds`` and ``max_steps``
        are copied into the base configuration.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    dict
        ``base_config`` (an :class:`~amplituhedron.experiments.config.ExperimentConfig`), ``axes`` (name to
        the
        list of values kept), ``grid_size`` (runs before any shortening), ``runs`` (runs after it) and
        ``notes``
        (one line for each shortened axis).

    Raises
    ------
    ValidationError
        If the goal is empty, a limit is unknown or invalid, an axis is malformed or names a parameter the
        task
        does not read, or the base configuration is invalid.
    """
    if not isinstance(goal, str) or not goal.strip():
        raise ValidationError("design_sweep needs a goal in words")
    budget = _run_budget(limits)
    reply = run_copilot(
        _FEATURE,
        SWEEP_PROMPT.name,
        {"tasks": _catalogue(), "goal": goal.strip()},
        client=client,
        schema=SWEEP_SCHEMA,
    )
    data = reply.data or {}
    parameters = data.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValidationError("the base parameters of a sweep must be an object")
    base = ExperimentConfig(
        name=str(data.get("name", "")),
        task=str(data.get("task", "")),
        parameters=dict(parameters),
        limits={key: value for key, value in limits.items() if key in LIMIT_KEYS},
    ).validate()
    axes = _axes(data.get("axes"), base.task)
    grid_size = math.prod(len(values) for values in axes.values())
    notes: list[str] = []
    kept = _fit(axes, budget, notes)
    runs = math.prod(len(values) for values in kept.values())
    return {"base_config": base, "axes": kept, "grid_size": grid_size, "runs": runs, "notes": notes}


def _catalogue() -> str:
    return "; ".join(
        f"{name} [{', '.join(PARAMETER_NAMES[name])}]" if name in PARAMETER_NAMES else name
        for name in available_tasks()
    )


def _run_budget(limits: Any) -> int | None:
    if not isinstance(limits, Mapping):
        raise ValidationError("limits must be a dictionary")
    unknown = sorted(set(limits) - set(LIMIT_KEYS) - {"max_runs"})
    if unknown:
        raise ValidationError(f"unknown limit {unknown[0]!r}; choose max_runs or one of {LIMIT_KEYS}")
    budget = limits.get("max_runs")
    if budget is None:
        return None
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValidationError("max_runs must be an integer of at least 1")
    return budget


def _axes(raw: Any, task: str) -> dict[str, list[Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValidationError("the sweep needs at least one axis")
    known = PARAMETER_NAMES.get(task)
    axes: dict[str, list[Any]] = {}
    for axis in raw:
        if not isinstance(axis, Mapping) or "name" not in axis or "values" not in axis:
            raise ValidationError("each axis needs a name and a list of values")
        name = str(axis["name"])
        values = axis["values"]
        if not name:
            raise ValidationError("an axis needs a name")
        if name in axes:
            raise ValidationError(f"axis {name!r} is given twice")
        if known is not None and name not in known:
            raise ValidationError(f"task {task!r} does not read the parameter {name!r}")
        if not isinstance(values, list) or not values:
            raise ValidationError(f"axis {name!r} needs a non-empty list of values")
        if not all(isinstance(value, _SCALARS) for value in values):
            raise ValidationError(f"axis {name!r} takes only numbers, text or booleans")
        encoded = [json.dumps(value) for value in values]
        if len(set(encoded)) != len(encoded):
            raise ValidationError(f"axis {name!r} repeats a value")
        axes[name] = list(values)
    return axes


def _fit(axes: dict[str, list[Any]], budget: int | None, notes: list[str]) -> dict[str, list[Any]]:
    sizes = {name: len(values) for name, values in axes.items()}
    if budget is not None:
        while math.prod(sizes.values()) > budget:
            longest = max(sizes, key=lambda name: sizes[name])
            sizes[longest] -= 1
        for name, values in axes.items():
            if sizes[name] < len(values):
                notes.append(
                    f"axis {name!r} shortened from {len(values)} to {sizes[name]} values to fit "
                    f"max_runs={budget}"
                )
    return {name: values[: sizes[name]] for name, values in axes.items()}
