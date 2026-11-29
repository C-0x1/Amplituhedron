"""The experiment planner: proposals become configurations only when the laboratory accepts them."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.planner import PARAMETER_NAMES, PLAN_PROMPT, plan_experiments
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig, available_tasks, register_task, unregister_task

GOAL = "How many positroid cells does Gr(2, 4) have?"


def _reply(*proposals: dict) -> str:
    return json.dumps({"proposals": list(proposals)})


def _census(name: str = "census", **parameters: int) -> dict:
    return {"name": name, "task": "cell_census", "parameters": parameters or {"k": 2, "n": 4}}


def _last_user_text(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_a_valid_proposal_becomes_a_configuration():
    (config,) = plan_experiments(GOAL, client=mock_client([_reply(_census())]))
    assert isinstance(config, ExperimentConfig)
    assert config.task == "cell_census"
    assert config.parameters == {"k": 2, "n": 4}


def test_the_registered_tasks_and_their_parameters_are_offered_to_the_model():
    client = mock_client([_reply()])
    plan_experiments(GOAL, client=client)
    text = _last_user_text(client)
    assert "cell_census [k, n, chunk]" in text
    assert GOAL in text
    assert PLAN_PROMPT.name == "plan-experiments"
    assert set(PARAMETER_NAMES) <= set(available_tasks())


def test_a_parameter_the_task_does_not_read_is_dropped_with_a_warning():
    with pytest.warns(UserWarning, match="does not read"):
        assert plan_experiments(GOAL, client=mock_client([_reply(_census(m=3))])) == []


def test_an_unregistered_task_is_dropped_with_a_warning():
    proposal = {"name": "ghost", "task": "no-such-task", "parameters": {}}
    with pytest.warns(UserWarning, match="no-such-task"):
        assert plan_experiments(GOAL, client=mock_client([_reply(proposal)])) == []


def test_an_invalid_field_is_dropped_while_the_valid_proposals_are_kept():
    bad = {"name": "", "task": "cell_census", "parameters": {"k": 2, "n": 4}}
    with pytest.warns(UserWarning, match="non-empty"):
        accepted = plan_experiments(GOAL, client=mock_client([_reply(bad, _census("good"))]))
    assert [config.name for config in accepted] == ["good"]


def test_count_limits_the_number_of_accepted_configurations():
    client = mock_client([_reply(_census("a"), _census("b"), _census("c"))])
    accepted = plan_experiments(GOAL, client=client, count=2)
    assert [config.name for config in accepted] == ["a", "b"]


def test_a_plugin_task_is_checked_for_registration_only():
    def plugin_task(config):  # pragma: no cover - the planner never runs the task
        return {}

    register_task("planner-test-plugin", plugin_task)
    try:
        proposal = {"name": "plug", "task": "planner-test-plugin", "parameters": {"anything": 1}}
        (config,) = plan_experiments(GOAL, client=mock_client([_reply(proposal)]))
        assert config.task == "planner-test-plugin"
    finally:
        unregister_task("planner-test-plugin")


@pytest.mark.parametrize("goal", ["", "   "])
def test_an_empty_goal_is_refused(goal):
    with pytest.raises(ValidationError):
        plan_experiments(goal, client=mock_client([]))


def test_a_count_below_one_is_refused():
    with pytest.raises(ValidationError):
        plan_experiments(GOAL, client=mock_client([_reply()]), count=0)
