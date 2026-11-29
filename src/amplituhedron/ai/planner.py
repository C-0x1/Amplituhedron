"""Experiment planning: proposals become configurations only when the laboratory accepts them.

The model answers with JSON proposals of experiments. Each proposal is turned into an
:class:`~amplituhedron.experiments.config.ExperimentConfig` and validated: the task must be registered, the
configuration must pass :meth:`~amplituhedron.experiments.config.ExperimentConfig.validate`, and for the
built-in
tasks every parameter name must be one the task reads. A proposal that fails any of these is dropped and a
:class:`UserWarning` says why, so that a plausible but wrong suggestion never reaches the runner.

Examples
--------
>>> import json
>>> from amplituhedron.ai.mock import mock_client
>>> reply = {"proposals": [{"name": "census", "task": "cell_census", "parameters": {"k": 2, "n": 4}}]}
>>> [config.task for config in plan_experiments("count the cells", client=mock_client([json.dumps(reply)]))]
['cell_census']
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig, available_tasks

__all__ = ["PARAMETER_NAMES", "PLAN_PROMPT", "PLAN_SCHEMA", "plan_experiments"]
__features__ = ("AI32",)

PARAMETER_NAMES: dict[str, tuple[str, ...]] = {
    "cell_census": ("k", "n", "chunk"),
    "sample_positivity": ("k", "n", "count"),
    "form_independence": ("n", "m", "points"),
}
"""The parameter names that the built-in tasks read. A task not listed here is checked for registration
only."""

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "task": {"type": "string"},
                    "parameters": {"type": "object"},
                    "notes": {"type": "string"},
                },
                "required": ["name", "task", "parameters"],
            },
        }
    },
    "required": ["proposals"],
}
"""The JSON Schema of the model's reply: a list of experiment proposals."""

PLAN_PROMPT = register_prompt(
    PromptTemplate(
        "plan-experiments",
        "1",
        "Propose up to {{count}} experiments that serve the goal below. Use only these registered tasks, "
        "with "
        "the parameter names given in brackets: {{tasks}}. Reply with JSON proposals, each with name, task, "
        "parameters and notes.\n\nGoal: {{goal}}",
    )
)
"""The prompt template of :func:`plan_experiments`."""

_FEATURE = "AI32"


def _catalogue() -> str:
    entries = []
    for name in available_tasks():
        if name in PARAMETER_NAMES:
            entries.append(f"{name} [{', '.join(PARAMETER_NAMES[name])}]")
        else:
            entries.append(name)
    return "; ".join(entries)


def _config_from(proposal: Mapping[str, Any]) -> ExperimentConfig:
    parameters = proposal["parameters"]
    if not isinstance(parameters, Mapping):
        raise ValidationError("the parameters of a proposal must be an object")
    task = str(proposal["task"])
    if task in PARAMETER_NAMES:
        unknown = sorted(set(parameters) - set(PARAMETER_NAMES[task]))
        if unknown:
            raise ValidationError(f"task {task!r} does not read the parameters {unknown}")
    config = ExperimentConfig(
        name=str(proposal["name"]),
        task=task,
        parameters=dict(parameters),
        notes=str(proposal.get("notes", "")),
    )
    return config.validate()


def plan_experiments(
    goal: str, client: SupportsComplete | None = None, count: int = 3
) -> list[ExperimentConfig]:
    """Propose experiments for a goal and keep only the proposals that the laboratory accepts.

    Parameters
    ----------
    goal
        The question the experiments should help answer, in plain words.
    client
        The chat client; ``None`` uses the configured client.
    count
        The largest number of accepted configurations returned.

    Returns
    -------
    list of ExperimentConfig
        The validated configurations, in the order of the proposals. A proposal with an unknown task, an
        unknown parameter name or an invalid field is dropped with a :class:`UserWarning`.

    Raises
    ------
    ValidationError
        If the goal is empty or ``count`` is below 1.
    """
    if not isinstance(goal, str) or not goal.strip():
        raise ValidationError("plan_experiments needs a goal in words")
    if count < 1:
        raise ValidationError("count must be at least 1")
    tasks = {"tasks": available_tasks(), "parameters": {k: list(v) for k, v in PARAMETER_NAMES.items()}}
    reply = run_copilot(
        _FEATURE,
        PLAN_PROMPT.name,
        {"count": str(count), "tasks": _catalogue(), "goal": goal.strip()},
        client=client,
        evidence=[{"name": "registered_tasks", "arguments": {}, "result": tasks}],
        schema=PLAN_SCHEMA,
    )
    accepted: list[ExperimentConfig] = []
    for proposal in (reply.data or {}).get("proposals", []):
        if len(accepted) == count:
            break
        try:
            accepted.append(_config_from(proposal))
        except (ValidationError, KeyError, TypeError) as exc:
            warnings.warn(f"plan proposal dropped: {exc}", UserWarning, stacklevel=2)
    return accepted
