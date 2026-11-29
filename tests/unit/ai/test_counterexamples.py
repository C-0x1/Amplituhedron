"""Counterexample hunts: the laboratory runs the trials, the model proposes ranges, the notebook records."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.counterexamples import hunt
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError
from amplituhedron.research.conjectures import ConjectureNotebook

CLAIM = "cells(1, n) == 2**n"
TRUE_CLAIM = "cells(1, n) == 2**n - 1"


@pytest.fixture
def notebook(tmp_path):
    return ConjectureNotebook(tmp_path / "conjectures.json")


def _user_prompt(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_grid_hunt_finds_the_counterexample_at_n_equals_one(notebook):
    claim = notebook.add(CLAIM, parameters={"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n")
    client = mock_client(["The hunt refutes the claim at n = 1."])
    result = hunt(claim.id, notebook, client=client)
    report = result.evidence[-1]["result"]
    assert report["counterexample"] == {"n": 1}
    assert report["points_tested"] == 1
    assert notebook.get(claim.id).status == "refuted"
    assert notebook.get(claim.id).evidence[-1]["counterexample"] == {
        "point": {"n": 1},
        "falsifier": "cells(1, n) == 2 ** n",
    }
    assert result.label is Label.VERIFIED
    assert result.feature == "AI28"


def test_a_surviving_hunt_is_recorded_as_evidence_without_changing_the_status(notebook):
    claim = notebook.add(TRUE_CLAIM, parameters={"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n - 1")
    result = hunt(claim.id, notebook, client=mock_client(["No counterexample in six points."]))
    report = result.evidence[-1]["result"]
    assert report["counterexample"] is None
    assert report["points_tested"] == 6
    stored = notebook.get(claim.id)
    assert stored.status == "open"
    assert stored.evidence[-1]["outcome"] == "consistent"
    assert "grid hunt survived 6 points" in stored.evidence[-1]["description"]


def test_the_prompt_states_the_conjecture_and_the_outcome(notebook):
    claim = notebook.add(CLAIM, parameters={"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n")
    client = mock_client(["Refuted."])
    hunt(claim.id, notebook, client=client)
    prompt = _user_prompt(client)
    assert CLAIM in prompt
    assert "a counterexample at {'n': 1}" in prompt


def test_random_hunts_with_the_same_seed_test_the_same_points(notebook):
    claim = notebook.add(TRUE_CLAIM, parameters={"n": (1, 8)}, falsifier="cells(1, n) == 2 ** n - 1")
    first = hunt(claim.id, notebook, strategy="random", budget=4, seed=7, client=mock_client(["ok"]))
    second = hunt(claim.id, notebook, strategy="random", budget=4, seed=7, client=mock_client(["ok"]))
    assert first.evidence[-1]["result"]["points_tested"] == 4
    assert first.evidence[-1]["result"]["counterexample"] == second.evidence[-1]["result"]["counterexample"]


def test_model_proposed_ranges_are_clipped_and_unknown_parameters_ignored(notebook):
    claim = notebook.add(CLAIM, parameters={"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n")
    proposal = json.dumps(
        {
            "ranges": [
                {"name": "n", "low": 2, "high": 40},
                {"name": "m", "low": 0, "high": 1},
            ]
        }
    )
    client = mock_client([proposal, "The hunt refutes the claim at n = 2."])
    result = hunt(claim.id, notebook, strategy="model", client=client)
    report = result.evidence[-1]["result"]
    assert report["ranges"] == {"n": [2, 6]}
    assert report["counterexample"] == {"n": 2}
    assert any("unknown parameter 'm'" in warning for warning in result.warnings)


def test_a_model_range_outside_the_notebook_is_ignored(notebook):
    claim = notebook.add(CLAIM, parameters={"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n")
    proposal = json.dumps({"ranges": [{"name": "n", "low": 20, "high": 30}]})
    client = mock_client([proposal, "Refuted."])
    result = hunt(claim.id, notebook, strategy="model", client=client)
    assert result.evidence[-1]["result"]["ranges"] == {"n": [1, 6]}
    assert any("outside the notebook range" in warning for warning in result.warnings)


def test_points_outside_the_falsifier_domain_are_counted_not_tested(notebook):
    # n = 8 is enumerated; n = 9 and 10 exceed the max_cells limit; n = 11 and 12 are outside 1 <= n <= 10.
    claim = notebook.add(TRUE_CLAIM, parameters={"n": (8, 12)}, falsifier="cells(1, n) == 2 ** n - 1")
    result = hunt(claim.id, notebook, client=mock_client(["ok"]))
    report = result.evidence[-1]["result"]
    assert report["points_tested"] == 1
    assert report["unevaluable_points"] == 4


def test_a_budget_limits_the_grid(notebook):
    claim = notebook.add(TRUE_CLAIM, parameters={"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n - 1")
    result = hunt(claim.id, notebook, budget=3, client=mock_client(["ok"]))
    assert result.evidence[-1]["result"]["points_tested"] == 3


def test_a_conjecture_without_a_falsifier_cannot_be_hunted(notebook):
    claim = notebook.add("cells(1, n) is positive", parameters={"n": (1, 6)})
    with pytest.raises(ValidationError):
        hunt(claim.id, notebook, client=mock_client(["unused"]))


@pytest.mark.parametrize(("strategy", "budget"), [("spiral", 5), ("grid", 0)])
def test_bad_strategy_or_budget_is_refused(notebook, strategy, budget):
    claim = notebook.add(CLAIM, parameters={"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n")
    with pytest.raises(ValidationError):
        hunt(claim.id, notebook, strategy=strategy, budget=budget, client=mock_client(["unused"]))
