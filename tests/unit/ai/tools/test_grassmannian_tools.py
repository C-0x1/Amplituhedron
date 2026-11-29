"""Grassmannian tools: Plücker coordinates, positivity, sampling, relations and determinants."""

from __future__ import annotations

import pytest

from amplituhedron.ai.toolkit import call_tool, registered_tools, tool_specs
from amplituhedron.ai.tools import grassmannian_tools as gt

TP_POINT = [[1, 0, -1, -2], [0, 1, 3, 4]]

NAMES = {
    "plucker_coordinates",
    "classify_positivity",
    "sample_positive_matrix",
    "check_plucker_relations",
    "exact_determinant",
}


def test_all_five_tools_are_registered_with_their_schemas():
    tools = registered_tools()
    assert set(tools) >= NAMES
    assert tools["classify_positivity"].parameters["required"] == ["matrix"]
    sample = tools["sample_positive_matrix"].parameters
    assert sample["required"] == ["k", "n"]
    assert sample["properties"]["k"]["type"] == "integer"
    assert sample["properties"]["method"]["enum"] == ["cauchy", "moment", "bridge", "wide"]
    assert sample["properties"]["seed"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]
    assert tools["plucker_coordinates"].status.value == "exact"


def test_plucker_coordinates_lists_every_minor_in_lexicographic_order():
    result = call_tool("plucker_coordinates", {"matrix": TP_POINT})
    assert result["ok"] is True
    assert result["status"] == "exact"
    values = result["result"]
    assert len(values) == 6
    assert values[0] == {"columns": [1, 2], "value": "1"}
    assert [entry["columns"] for entry in values] == [
        [1, 2],
        [1, 3],
        [1, 4],
        [2, 3],
        [2, 4],
        [3, 4],
    ]


def test_classify_positivity_recognises_a_totally_positive_point():
    result = call_tool("classify_positivity", {"matrix": TP_POINT})
    assert result["ok"] is True
    assert result["result"] == "totally-positive"
    assert result["status"] == "exact"


def test_classify_positivity_reports_a_point_that_is_not_positive():
    result = call_tool("classify_positivity", {"matrix": [[1, 0, 1], [0, 1, -1]]})
    assert result["ok"] is True
    assert result["result"] == "not-positive"


def test_sample_positive_matrix_returns_a_totally_positive_matrix():
    result = call_tool("sample_positive_matrix", {"k": 2, "n": 4, "seed": 3})
    assert result["ok"] is True
    payload = result["result"]
    assert payload["method"] == "cauchy"
    assert payload["seed"] == 3
    assert len(payload["matrix"]) == 2
    assert all(len(row) == 4 for row in payload["matrix"])
    assert all(isinstance(x, str) for row in payload["matrix"] for x in row)
    assert call_tool("classify_positivity", {"matrix": payload["matrix"]})["result"] == "totally-positive"


def test_sample_positive_matrix_is_reproducible_for_a_seed():
    first = call_tool("sample_positive_matrix", {"k": 2, "n": 5, "method": "bridge", "seed": 11})
    second = call_tool("sample_positive_matrix", {"k": 2, "n": 5, "method": "bridge", "seed": 11})
    assert first["result"] == second["result"]


def test_sample_positive_matrix_rejects_unknown_methods_and_bad_shapes():
    unknown = call_tool("sample_positive_matrix", {"k": 2, "n": 4, "method": "sobol"})
    assert unknown["ok"] is False
    assert unknown["error"] == "ValidationError"
    bad_shape = call_tool("sample_positive_matrix", {"k": 4, "n": 4})
    assert bad_shape["ok"] is False
    assert bad_shape["error"] == "ValidationError"


def test_check_plucker_relations_is_satisfied_by_any_matrix_minors():
    result = call_tool("check_plucker_relations", {"matrix": [["1/2", 3, 0, -1], [2, "5/3", 1, 4]]})
    assert result["ok"] is True
    assert result["result"] == {"satisfied": True, "violations": 0}


def test_exact_determinant_is_exact_for_integers_and_fractions():
    assert call_tool("exact_determinant", {"matrix": [[1, 2], [3, 4]]})["result"] == "-2"
    assert call_tool("exact_determinant", {"matrix": [["1/2", 0], [0, "2/3"]]})["result"] == "1/3"
    assert call_tool("exact_determinant", {"matrix": [[7]]})["result"] == "7"


def test_exact_determinant_rejects_a_non_square_matrix():
    outcome = call_tool("exact_determinant", {"matrix": TP_POINT})
    assert outcome["ok"] is False
    assert outcome["error"] == "DimensionError"


def test_ragged_and_non_rational_entries_are_structured_failures():
    ragged = call_tool("plucker_coordinates", {"matrix": [[1, 2], [3]]})
    assert ragged["ok"] is False
    assert ragged["error"] == "ValidationError"
    floaty = call_tool("classify_positivity", {"matrix": [[1.5, 2]]})
    assert floaty["ok"] is False
    assert floaty["error"] == "ValidationError"


def test_specifications_of_the_grassmannian_tools_carry_descriptions():
    specs = {spec.name: spec for spec in tool_specs(sorted(NAMES))}
    assert set(specs) == NAMES
    for spec in specs.values():
        assert spec.description
        assert spec.parameters["type"] == "object"


@pytest.mark.parametrize("name", sorted(NAMES))
def test_each_tool_is_a_plain_function_of_its_module(name):
    entry = registered_tools()[name]
    assert entry.module == gt.__name__
    assert name in gt.__all__
