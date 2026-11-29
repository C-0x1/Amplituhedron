"""Notebook magics: registration on a fake shell, and the choice of explainer for a cell's last value."""

from __future__ import annotations

import subprocess
import sys
import types
from fractions import Fraction

import pytest

from amplituhedron.ai.labels import Label
from amplituhedron.ai.magics import MAGIC_NAMES, explain_value, load_ipython_extension, register_magics
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import OptionalDependencyError, ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import count_cells
from amplituhedron.positroids.plabic import PlabicGraph


class FakeOutcome:
    def __init__(self, result=None, error_in_exec=None, error_before_exec=None):
        self.result = result
        self.error_in_exec = error_in_exec
        self.error_before_exec = error_before_exec


class FakeShell:
    """The two methods of an IPython shell that the magics use."""

    def __init__(self, outcome: FakeOutcome | None = None):
        self.magics: dict[str, tuple[str, object]] = {}
        self.cells: list[str] = []
        self.outcome = outcome or FakeOutcome()

    def register_magic_function(self, function, magic_kind="line", magic_name=None):
        self.magics[magic_name] = (magic_kind, function)

    def run_cell(self, cell):
        self.cells.append(cell)
        return self.outcome


def _last_user_text(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_the_magics_register_on_a_fake_ipython_object():
    shell = FakeShell()
    load_ipython_extension(shell)
    assert set(shell.magics) == set(MAGIC_NAMES) == {"amp_ask", "amp_explain"}
    assert shell.magics["amp_ask"][0] == "line"
    assert shell.magics["amp_explain"][0] == "cell"
    assert all(callable(function) for _, function in shell.magics.values())


def test_an_object_that_cannot_register_magics_is_refused():
    with pytest.raises(ValidationError):
        load_ipython_extension(object())


def test_importing_the_module_without_ipython_does_not_fail():
    code = (
        "import sys; sys.modules['IPython'] = None; import amplituhedron.ai.magics as m; print(m.MAGIC_NAMES)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "('amp_ask', 'amp_explain')"


def test_amp_ask_sends_the_question_to_the_laboratory():
    client = mock_client(["The laboratory has tools for positroid cells."])
    shell = FakeShell()
    load_ipython_extension(shell, client=client)
    result = shell.magics["amp_ask"][1]("  which tools are there?  ")
    assert result.text == "The laboratory has tools for positroid cells."
    assert result.feature == "AI21"
    assert "which tools are there?" in _last_user_text(client)


def test_amp_ask_without_a_question_explains_its_use_and_makes_no_call():
    client = mock_client([])
    shell = FakeShell()
    load_ipython_extension(shell, client=client)
    result = shell.magics["amp_ask"][1]("   ")
    assert "%amp_ask" in result.text
    assert client.responder.calls == []


def test_amp_explain_runs_the_cell_and_explains_a_cell_value_with_the_cell_explainer():
    client = mock_client(["This is the top cell."])
    shell = FakeShell(FakeOutcome(result=AffinePermutation((3, 4, 5, 6))))
    load_ipython_extension(shell, client=client)
    result = shell.magics["amp_explain"][1]("", "AffinePermutation((3, 4, 5, 6))")
    assert shell.cells == ["AffinePermutation((3, 4, 5, 6))"]
    assert result.feature == "AI22"
    assert "- dimension 4" in _last_user_text(client)


def test_amp_explain_diagnoses_an_exception_raised_by_the_cell():
    client = mock_client([])
    shell = FakeShell(
        FakeOutcome(error_in_exec=OptionalDependencyError("pip install 'amplituhedron[accel]'"))
    )
    load_ipython_extension(shell, client=client)
    result = shell.magics["amp_explain"][1]("", "import jax")
    assert "pip install 'amplituhedron[accel]'" in result.text
    assert result.feature == "AI45"
    assert client.responder.calls == []


def test_amp_explain_diagnoses_an_error_before_execution():
    shell = FakeShell(FakeOutcome(error_before_exec=SyntaxError("invalid syntax")))
    load_ipython_extension(shell)
    assert shell.magics["amp_explain"][1]("", "x = (").data["class"] == "SyntaxError"


def test_a_cell_without_a_last_value_gets_a_fixed_message_and_no_model_call():
    client = mock_client([])
    shell = FakeShell(FakeOutcome(result=None))
    load_ipython_extension(shell, client=client)
    result = shell.magics["amp_explain"][1]("", "x = 1")
    assert result.text.startswith("The cell has no last value to explain.")
    assert result.label is Label.UNVERIFIED
    assert client.responder.calls == []


@pytest.mark.parametrize(
    ("value", "feature"),
    [
        (AffinePermutation((2, 5, 4, 7)), "AI22"),
        (PlabicGraph.from_affine(AffinePermutation((3, 4, 5, 6))), "AI22"),
        ([[1, 0, -1], [0, 1, Fraction(1, 2)]], "AI22"),
        (Result(33, Provenance(Status.EXACT, "enumeration")), "AI24"),
        (count_cells, "AI49"),
        ({"cells": 33}, "AI46"),
    ],
)
def test_each_kind_of_value_goes_to_its_own_explainer(value, feature):
    result = explain_value(value, client=mock_client(["An explanation without numbers."]))
    assert result.feature == feature


def test_an_exception_value_is_diagnosed():
    assert explain_value(ValidationError("bad")).data["class"] == "ValidationError"


def test_a_value_without_an_explainer_is_described_for_the_model():
    client = mock_client(["It is a small table."])
    result = explain_value({"cells": 33}, client=client)
    assert result.text == "It is a small table."
    assert "33" in _last_user_text(client)


def test_a_ragged_or_non_numeric_list_is_not_treated_as_a_matrix():
    for value in ([[1, 2], [3]], [["a", "b"]], [[]], "text"):
        result = explain_value(value, client=mock_client(["A plain value."]))
        assert result.feature == "AI46"


def test_register_magics_uses_the_running_shell(monkeypatch):
    shell = FakeShell()
    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: shell
    monkeypatch.setitem(sys.modules, "IPython", fake)
    assert register_magics() is True
    assert set(shell.magics) == set(MAGIC_NAMES)


def test_register_magics_returns_false_without_a_running_shell(monkeypatch):
    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: None
    monkeypatch.setitem(sys.modules, "IPython", fake)
    assert register_magics() is False


def test_register_magics_returns_false_when_ipython_is_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "IPython", None)
    assert register_magics() is False
