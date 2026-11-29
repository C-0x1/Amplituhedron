"""Tool registry: schema derivation, validated calls that never raise, exports and exact-value helpers."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

import pytest

from amplituhedron.ai.messages import ToolSpec
from amplituhedron.ai.toolkit import (
    MatrixInput,
    RegisteredTool,
    call_tool,
    exact_matrix,
    exact_scalar,
    export_anthropic,
    export_mcp,
    export_openai,
    fraction_text,
    registered_tools,
    tool,
    tool_specs,
    unregister_tool,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status


def sample_count(k: int, n: int, label: str = "run", weights: list[float] | None = None) -> int:
    """Count something in a sample.

    A longer explanation that is not part of the summary line.

    Parameters
    ----------
    k
        The first integer, at least one.
    n
        The second integer.
    label
        A short name for the run.
    weights
        Optional weights, one per row.

    Returns
    -------
    int
        The product of the two integers.
    """
    return k * n


def pick_method(method: Literal["cauchy", "uniform"] = "cauchy", seed: int | None = None) -> str:
    """Choose a sampling method.

    Parameters
    ----------
    method
        The sampling method.
    seed
        Optional seed for the generator.
    """
    return method


def take_matrix(rows: MatrixInput) -> int:
    """Count the rows of a matrix.

    Parameters
    ----------
    rows
        The matrix, as rows of integers or "p/q" strings.
    """
    return len(exact_matrix(rows))


def explode(x: int) -> int:
    """Always fail.

    Parameters
    ----------
    x
        Ignored.
    """
    raise ZeroDivisionError("boom")


def unserialisable(x: int) -> object:
    """Return an object that cannot be encoded.

    Parameters
    ----------
    x
        Ignored.
    """
    return object()


def exact_answer(x: int) -> Result[int]:
    """Return a theorem-level result.

    Parameters
    ----------
    x
        The argument, doubled.
    """
    return Result(2 * x, Provenance(Status.THEOREM, "doubling"))


def shared_docs(x: int, y: int) -> int:
    """Add two integers.

    Parameters
    ----------
    x, y
        Both integers share this description.
    """
    return x + y


@pytest.fixture
def register():
    """Register test tools and remove them again after the test."""
    added: list[str] = []

    def add(function, **options):
        tool(**options)(function)
        added.append(options.get("name") or function.__name__)
        return function

    yield add
    for key in added:
        unregister_tool(key)


def test_schema_lists_required_and_optional_parameters_with_types(register):
    register(sample_count)
    entry = registered_tools()["sample_count"]
    assert isinstance(entry, RegisteredTool)
    schema = entry.parameters
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"k", "n", "label", "weights"}
    assert schema["properties"]["k"]["type"] == "integer"
    assert schema["properties"]["label"]["type"] == "string"
    assert schema["properties"]["weights"] == {
        "anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}],
        "description": "Optional weights, one per row.",
    }
    assert schema["required"] == ["k", "n"]
    assert tuple(schema["required"]) == ("k", "n")
    assert schema["properties"]["k"]["description"] == "The first integer, at least one."


def test_literal_and_union_hints_become_enum_and_any_of(register):
    register(pick_method)
    schema = registered_tools()["pick_method"].parameters
    assert schema["properties"]["method"]["enum"] == ["cauchy", "uniform"]
    assert schema["properties"]["seed"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]
    assert "required" not in schema


def test_default_description_is_the_first_docstring_paragraph(register):
    register(sample_count)
    assert registered_tools()["sample_count"].description == "Count something in a sample."


def test_explicit_name_description_and_status_are_used(register):
    register(sample_count, name="probe_custom", description="Custom   text.", status="numeric")
    entry = registered_tools()["probe_custom"]
    assert entry.description == "Custom text."
    assert entry.status is Status.NUMERIC
    result = call_tool("probe_custom", {"k": 2, "n": 5})
    assert result["ok"] is True
    assert result["status"] == "numeric"
    assert result["tool"] == "probe_custom"


def test_bare_decorator_form_registers_under_the_function_name():
    @tool
    def bare_probe_tool(x: int) -> int:
        """Return the argument.

        Parameters
        ----------
        x
            Any integer.
        """
        return x

    try:
        assert "bare_probe_tool" in registered_tools()
        assert call_tool("bare_probe_tool", {"x": 4})["result"] == 4
    finally:
        unregister_tool("bare_probe_tool")


def test_call_tool_returns_the_plain_result_with_the_declared_status(register):
    register(sample_count)
    assert call_tool("sample_count", {"k": 2, "n": 3}) == {
        "ok": True,
        "result": 6,
        "status": "exact",
        "tool": "sample_count",
    }


def test_result_objects_supply_their_own_status(register):
    register(exact_answer)
    outcome = call_tool("exact_answer", {"x": 21})
    assert outcome["ok"] is True
    assert outcome["result"] == 42
    assert outcome["status"] == "theorem"


def test_matrix_arguments_are_accepted_as_rows_of_integers_or_fractions(register):
    register(take_matrix)
    assert call_tool("take_matrix", {"rows": [[1, "1/2"], [0, -3]]})["result"] == 2


def test_invalid_arguments_produce_a_structured_failure_never_an_exception(register):
    register(sample_count)
    cases = [
        {"k": 2},
        {"k": "2", "n": 3},
        {"k": True, "n": 3},
        {"k": 2, "n": 3, "extra": 1},
        {"k": 2, "n": 3, "weights": ["a"]},
        {"k": None, "n": 3},
        ["not", "a", "mapping"],
    ]
    for arguments in cases:
        outcome = call_tool("sample_count", arguments)
        assert outcome["ok"] is False
        assert outcome["error"] == "ValidationError"
        assert outcome["tool"] == "sample_count"
        assert outcome["message"]


def test_enum_values_and_missing_arguments_are_checked(register):
    register(pick_method)
    register(sample_count)
    assert call_tool("pick_method", {"method": "uniform"})["result"] == "uniform"
    assert call_tool("pick_method")["result"] == "cauchy"
    missing = call_tool("sample_count")
    assert missing["ok"] is False
    assert "missing required argument(s)" in missing["message"]


def test_enum_and_matrix_violations_are_reported(register):
    register(pick_method)
    register(take_matrix)
    bad_method = call_tool("pick_method", {"method": "sobol"})
    assert bad_method["ok"] is False
    assert "must be one of" in bad_method["message"]
    bad_matrix = call_tool("take_matrix", {"rows": [[1.5]]})
    assert bad_matrix["ok"] is False
    assert bad_matrix["error"] == "ValidationError"


def test_ragged_matrix_is_reported_as_a_validation_error(register):
    register(take_matrix)
    outcome = call_tool("take_matrix", {"rows": [[1, 2], [3]]})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"
    assert "same length" in outcome["message"]


def test_unknown_tool_and_unusual_names_are_structured_failures():
    missing = call_tool("no_such_tool_anywhere")
    assert missing == {
        "ok": False,
        "error": "ValidationError",
        "message": "unknown tool 'no_such_tool_anywhere'",
        "tool": "no_such_tool_anywhere",
    }
    assert call_tool(["unhashable"])["ok"] is False  # type: ignore[arg-type]


def test_exceptions_inside_a_tool_become_failures(register):
    register(explode)
    assert call_tool("explode", {"x": 1}) == {
        "ok": False,
        "error": "ZeroDivisionError",
        "message": "boom",
        "tool": "explode",
    }


def test_results_that_cannot_be_encoded_become_failures(register):
    register(unserialisable)
    outcome = call_tool("unserialisable", {"x": 1})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"


def test_tool_specs_returns_named_specs_in_the_order_given(register):
    register(sample_count)
    register(pick_method)
    specs = tool_specs(["pick_method", "sample_count"])
    assert [spec.name for spec in specs] == ["pick_method", "sample_count"]
    assert all(isinstance(spec, ToolSpec) for spec in specs)
    everything = {spec.name for spec in tool_specs()}
    assert {"sample_count", "pick_method"} <= everything


def test_tool_specs_rejects_unknown_names():
    with pytest.raises(ValidationError, match="unknown tool 'nothing_here'"):
        tool_specs(["nothing_here"])


def test_the_three_export_formats_have_the_expected_top_level_keys(register):
    register(sample_count)
    specs = tool_specs(["sample_count"])
    openai = export_openai(specs)
    assert set(openai[0]) == {"type", "function"}
    assert openai[0]["type"] == "function"
    assert set(openai[0]["function"]) == {"name", "description", "parameters"}
    anthropic = export_anthropic(specs)
    assert set(anthropic[0]) == {"name", "description", "input_schema"}
    mcp = export_mcp(specs)
    assert set(mcp[0]) == {"name", "description", "inputSchema"}
    assert openai[0]["function"]["parameters"] == anthropic[0]["input_schema"] == mcp[0]["inputSchema"]


def test_exports_copy_the_schema_so_callers_cannot_change_the_registry(register):
    register(sample_count)
    specs = tool_specs(["sample_count"])
    export_anthropic(specs)[0]["input_schema"]["properties"].clear()
    assert registered_tools()["sample_count"].parameters["properties"]


def test_registration_rejects_bad_names_and_duplicates(register):
    with pytest.raises(ValidationError, match="must be 1 to 64"):
        tool(name="bad name")(sample_count)
    register(sample_count, name="dup_probe")

    def other(x: int) -> int:
        """Other.

        Parameters
        ----------
        x
            Value.
        """
        return x

    with pytest.raises(ValidationError, match="already registered"):
        tool(name="dup_probe")(other)
    # registering the same function again (for example after a reload) replaces the entry
    register(sample_count, name="dup_probe")


def test_registration_rejects_unsupported_signatures():
    def untyped(x):
        """Doc.

        Parameters
        ----------
        x
            Value.
        """
        return x

    def undocumented(x: int) -> int:
        """Doc only."""
        return x

    def no_docs_for_parameter(x: int) -> int:
        """Doc.

        Parameters
        ----------
        y
            Wrong name.
        """
        return x

    def variadic(*items: int) -> int:
        """Doc.

        Parameters
        ----------
        items
            Values.
        """
        return len(items)

    def unsupported(x: dict[str, int]) -> int:
        """Doc.

        Parameters
        ----------
        x
            Mapping.
        """
        return len(x)

    def silent(x: int) -> int:
        return x

    with pytest.raises(ValidationError, match="type hint"):
        tool(name="probe_untyped")(untyped)
    with pytest.raises(ValidationError, match="needs a description"):
        tool(name="probe_undocumented")(undocumented)
    with pytest.raises(ValidationError, match="needs a description"):
        tool(name="probe_wrong_name")(no_docs_for_parameter)
    with pytest.raises(ValidationError, match=r"\*args"):
        tool(name="probe_variadic")(variadic)
    with pytest.raises(ValidationError, match="unsupported type hint"):
        tool(name="probe_unsupported")(unsupported)
    with pytest.raises(ValidationError, match="needs a description or a docstring"):
        tool(name="probe_silent")(silent)
    for key in ("probe_untyped", "probe_undocumented", "probe_wrong_name", "probe_variadic"):
        assert key not in registered_tools()


def test_a_parameter_listed_with_several_names_shares_one_description(register):
    register(shared_docs, name="probe_shared")
    schema = registered_tools()["probe_shared"].parameters
    assert schema["properties"]["x"]["description"] == "Both integers share this description."
    assert schema["properties"]["y"]["description"] == "Both integers share this description."


def test_unregister_ignores_unknown_names():
    unregister_tool("never_registered_anywhere")
    assert "never_registered_anywhere" not in registered_tools()


def test_exact_scalar_accepts_integers_and_fraction_strings():
    assert exact_scalar(-4) == Fraction(-4, 1)
    assert exact_scalar("3/7") == Fraction(3, 7)
    assert exact_scalar("-2/6") == Fraction(-1, 3)


@pytest.mark.parametrize("value", [True, 1.5, None, "abc", "1/0"])
def test_exact_scalar_rejects_everything_else(value):
    with pytest.raises(ValidationError):
        exact_scalar(value)


def test_exact_matrix_converts_rows_and_rejects_empty_or_ragged_input():
    assert exact_matrix([[1, "1/2"], [0, 1]]) == [
        [Fraction(1), Fraction(1, 2)],
        [Fraction(0), Fraction(1)],
    ]
    with pytest.raises(ValidationError, match="at least one row"):
        exact_matrix([])
    with pytest.raises(ValidationError, match="same length"):
        exact_matrix([[1, 2], [3]])


def test_fraction_text_renders_fractions_and_integers():
    assert fraction_text(Fraction(13, 18000)) == "13/18000"
    assert fraction_text(Fraction(6, 4)) == "3/2"
    assert fraction_text(5) == "5"
    assert fraction_text("10/4") == "5/2"


def test_registered_tools_is_sorted_and_contains_only_entries(register):
    register(sample_count)
    register(pick_method)
    names = list(registered_tools())
    assert names == sorted(names)
    assert all(isinstance(entry, RegisteredTool) for entry in registered_tools().values())


def test_at_least_twenty_tools_are_registered_with_unique_names():
    tools = registered_tools()
    assert len(tools) >= 20
    assert all(key == entry.name for key, entry in tools.items())
    assert len({entry.name for entry in tools.values()}) == len(tools)
