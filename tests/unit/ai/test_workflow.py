"""The research workflow: a scripted plan is run, verified independently and reported, offline."""

from __future__ import annotations

import json
import logging
import math

import pytest

import amplituhedron.ai.workflow as workflow_module
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.workflow import (
    MAX_SAMPLES_CHECKED,
    WORKFLOW_STAGES,
    research_workflow,
    williams_f_vector,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig, register_task, unregister_task
from amplituhedron.experiments.runner import ExperimentRecord, ExperimentRunner
from amplituhedron.numerical.crossval import methods
from amplituhedron.positroids.enumeration import f_vector
from amplituhedron.research.reports import ReportBuilder

GOAL = "How many positroid cells does Gr(2, 4) have in each dimension?"
CENSUS = {"name": "census-2-4", "task": "cell_census", "parameters": {"k": 2, "n": 4}}
SAMPLING = {"name": "sampling", "task": "sample_positivity", "parameters": {"k": 2, "n": 5, "count": 6}}
FORMS = {"name": "forms", "task": "form_independence", "parameters": {"n": 5, "m": 2, "points": 2}}


def _plan(*proposals: dict) -> str:
    return json.dumps({"proposals": list(proposals)})


def _record(name: str, task: str, **parameters: int) -> ExperimentRecord:
    return ExperimentRunner(ExperimentConfig(name, task, parameters)).run()


def test_a_scripted_plan_runs_one_cell_census_and_the_report_contains_its_f_vector():
    client = mock_client([_plan(CENSUS), "The census found the cells of Gr(2, 4)."])
    outcome = research_workflow(GOAL, client=client)
    (record,) = outcome["records"]
    assert record.config.task == "cell_census" and record.status == "done"
    assert record.outputs["f_vector"] == [6, 12, 10, 4, 1]
    assert isinstance(outcome["report"], ReportBuilder)
    markdown = outcome["report"].render_markdown()
    assert "[6, 12, 10, 4, 1]" in markdown
    assert "The census found the cells of Gr(2, 4)." in markdown
    assert outcome["narrated"] is True and outcome["verified"] is True
    assert outcome["goal"] == GOAL and [c.name for c in outcome["plan"]] == ["census-2-4"]


def test_the_census_is_reproduced_and_cross_validated_with_an_independent_formula():
    outcome = research_workflow(GOAL, client=mock_client([_plan(CENSUS), "Prose."]))
    (row,) = outcome["verification"]
    assert row["name"] == "census-2-4" and row["task"] == "cell_census"
    assert row["reproduced"] is True and row["self_checks"] is True
    assert row["cross_validation"] == "agree" and row["status"] == "exact"
    assert row["methods"] == ["enumeration", "williams_generating_function"]
    assert row["verified"] is True
    markdown = outcome["report"].render_markdown()
    assert "## Verification" in markdown
    assert "| census-2-4 | cell_census | yes | yes | yes | agree | exact | yes |" in markdown
    assert "Williams' generating function" in markdown


def test_the_workflow_runs_offline_when_the_script_ends_after_the_plan():
    outcome = research_workflow(GOAL, client=mock_client([_plan(CENSUS)]))
    assert outcome["narrated"] is False and outcome["verified"] is True
    assert "[6, 12, 10, 4, 1]" in outcome["report"].render_markdown()
    assert any(e["stage"] == "reporter" and "no prose: ProviderError" in e["message"] for e in outcome["log"])


def test_every_stage_is_logged_in_order(caplog):
    with caplog.at_level(logging.INFO, logger="amplituhedron.ai.workflow"):
        outcome = research_workflow(GOAL, client=mock_client([_plan(CENSUS), "Prose."]))
    stages = [entry["stage"] for entry in outcome["log"]]
    assert stages == list(WORKFLOW_STAGES) == ["planner", "executor", "verifier", "reporter"]
    assert [record.getMessage() for record in caplog.records] == [
        f"{entry['stage']}: {entry['message']}" for entry in outcome["log"]
    ]
    assert "census-2-4: verified; cross-validation agree" in outcome["log"][2]["message"]
    assert f"Goal: {GOAL}" in outcome["report"].render_markdown()


def test_max_experiments_limits_the_runs():
    client = mock_client([_plan(CENSUS, SAMPLING, FORMS), "Prose."])
    outcome = research_workflow(GOAL, client=client, max_experiments=1)
    assert [record.config.name for record in outcome["records"]] == ["census-2-4"]


def test_sampled_matrices_are_classified_again_and_a_task_without_a_second_method_is_only_reproduced():
    client = mock_client([_plan(SAMPLING, FORMS), "Sampling prose.", "Forms prose."])
    outcome = research_workflow("Check positivity and triangulation independence.", client=client)
    sampling, forms = outcome["verification"]
    assert sampling["cross_validation"] == "agree" and sampling["status"] == "exact"
    assert sampling["methods"] == ["all_minors", "minimal_minors"]
    assert sampling["detail"].startswith("6 of 6 sampled matrices")
    assert forms["cross_validation"] == "not applicable" and forms["methods"] == []
    assert forms["reproduced"] is True and forms["self_checks"] is True and forms["verified"] is True
    assert outcome["verified"] is True


def test_only_the_first_samples_are_classified_again(monkeypatch):
    monkeypatch.setattr(workflow_module, "MAX_SAMPLES_CHECKED", 2)
    row = workflow_module._verify(_record("s", "sample_positivity", k=2, n=4, count=5))
    assert row["detail"].startswith("2 of 5 sampled matrices") and row["verified"] is True
    assert MAX_SAMPLES_CHECKED == 50


def test_a_census_that_disagrees_with_the_formula_is_not_verified():
    record = _record("c", "cell_census", k=2, n=4)
    record.outputs["f_vector"] = [6, 12, 10, 4, 2]
    row = workflow_module._verify(record)
    assert row["cross_validation"] == "disagree" and row["verified"] is False
    assert row["status"] == "exact"


def test_a_wrong_count_of_positive_samples_is_a_disagreement():
    record = _record("s", "sample_positivity", k=2, n=4, count=3)
    record.outputs["counts"]["totally-positive"] = 2
    row = workflow_module._verify(record)
    assert row["cross_validation"] == "disagree" and row["verified"] is False


def test_a_record_that_cannot_be_cross_validated_is_reported_and_not_verified():
    record = _record("c", "cell_census", k=2, n=4)
    del record.outputs["f_vector"]
    row = workflow_module._verify(record)
    assert row["cross_validation"] == "disagree" and row["verified"] is False
    assert row["detail"].startswith("the cross-validation could not be made: KeyError")


def test_a_failed_run_is_listed_and_the_workflow_is_not_verified():
    bad = {"name": "bad", "task": "cell_census", "parameters": {"k": 5, "n": 4}}
    outcome = research_workflow(GOAL, client=mock_client([_plan(bad, CENSUS)]))
    failed, good = outcome["verification"]
    assert failed["run_status"] == "failed" and failed["reproduced"] is None and failed["verified"] is False
    assert "0 < k < n" in failed["detail"]
    assert good["verified"] is True and outcome["verified"] is False
    assert (
        "| bad | cell_census | no | not applicable | not applicable |" in outcome["report"].render_markdown()
    )


def test_a_run_that_is_not_reproducible_is_not_verified():
    counter = iter(range(100))

    def unstable(config, rng, step):
        return {"value": next(counter), "validation": {"ran": True}}

    register_task("unstable-test-task", unstable)
    try:
        row = workflow_module._verify(_record("u", "unstable-test-task"))
    finally:
        unregister_task("unstable-test-task")
    assert row["reproduced"] is False and row["self_checks"] is True and row["verified"] is False
    assert row["status"] == "numeric" and row["cross_validation"] == "not applicable"


def test_a_failed_self_check_is_not_verified():
    def doubtful(config, rng, step):
        return {"value": 1, "validation": {"plausible": False}}

    register_task("doubtful-test-task", doubtful)
    try:
        row = workflow_module._verify(_record("d", "doubtful-test-task"))
    finally:
        unregister_task("doubtful-test-task")
    assert row["reproduced"] is True and row["self_checks"] is False and row["verified"] is False


def test_an_unusable_plan_gives_an_empty_result_with_a_report_that_says_so():
    outcome = research_workflow(GOAL, client=mock_client(["no json here"] * 3))
    assert outcome["plan"] == [] and outcome["records"] == [] and outcome["verification"] == []
    assert outcome["verified"] is False and outcome["narrated"] is False
    assert (
        outcome["log"][0]["stage"] == "planner" and "no plan: ValidationError" in outcome["log"][0]["message"]
    )
    assert "No experiment was run" in outcome["report"].render_markdown()


def test_a_provider_failure_in_the_planner_is_logged_and_not_raised():
    outcome = research_workflow(GOAL, client=mock_client([]))
    assert outcome["records"] == []
    assert "no plan: ProviderError" in outcome["log"][0]["message"]


def test_dropped_proposals_are_logged_and_do_not_warn(recwarn):
    ghost = {"name": "ghost", "task": "no-such-task", "parameters": {}}
    outcome = research_workflow(GOAL, client=mock_client([_plan(ghost, CENSUS), "Prose."]))
    planner = [entry["message"] for entry in outcome["log"] if entry["stage"] == "planner"]
    assert any("plan proposal dropped" in message and "no-such-task" in message for message in planner)
    assert planner[-1] == "1 experiment(s) accepted: census-2-4"
    assert len(recwarn) == 0


def test_the_goal_and_the_limit_are_validated():
    with pytest.raises(ValidationError, match="goal"):
        research_workflow("   ", client=mock_client([]))
    with pytest.raises(ValidationError, match="max_experiments"):
        research_workflow(GOAL, client=mock_client([]), max_experiments=0)


@pytest.mark.parametrize(("k", "n"), [(1, 2), (1, 5), (2, 4), (2, 6), (3, 6), (4, 6), (3, 7), (6, 7)])
def test_williams_generating_function_agrees_with_the_enumeration(k, n):
    counts = williams_f_vector(k, n)
    assert counts == f_vector(k, n)
    assert len(counts) == k * (n - k) + 1
    assert counts[0] == math.comb(n, k) and counts[-1] == 1


def test_williams_generating_function_for_k_equal_to_one_counts_the_supports():
    assert williams_f_vector(1, 6) == [math.comb(6, j) for j in range(1, 7)]


def test_williams_generating_function_rejects_invalid_parameters():
    for k, n in [(0, 3), (3, 3), (4, 3)]:
        with pytest.raises(ValidationError, match="0 < k < n"):
            williams_f_vector(k, n)


def test_the_independent_methods_are_registered_for_cross_validation_once():
    assert methods("positroid_f_vector") == ("enumeration", "williams_generating_function")
    assert methods("total_positivity") == ("all_minors", "minimal_minors")
    workflow_module._register_methods()
    assert methods("positroid_f_vector") == ("enumeration", "williams_generating_function")
