"""Tree tools: amplituhedron points, membership, boundary brackets, facets and triangulations."""

from __future__ import annotations

from amplituhedron.ai.toolkit import call_tool, registered_tools
from amplituhedron.ai.tools import tree_tools as tt
from amplituhedron.tree.cyclic_polytope import num_facets

C_GR24 = [[1, 0, -1, -2], [0, 1, 3, 4]]
IDENTITY_4 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
MOMENT_4x3 = [[1, 1, 1], [1, 2, 4], [1, 3, 9], [1, 4, 16]]

NAMES = {
    "amplituhedron_point",
    "membership",
    "boundary_bracket_values",
    "cyclic_polytope_facets",
    "triangulation_size",
}


def test_schemas_declare_the_matrix_arguments_and_the_optional_check_flag():
    tools = registered_tools()
    assert set(tools) >= NAMES
    point = tools["amplituhedron_point"].parameters
    assert point["required"] == ["C", "Z"]
    assert point["properties"]["check"]["type"] == "boolean"
    assert "check" not in point.get("required", [])
    assert tools["membership"].parameters["properties"]["m"]["type"] == "integer"


def test_amplituhedron_point_multiplies_c_and_z_exactly():
    result = call_tool("amplituhedron_point", {"C": C_GR24, "Z": IDENTITY_4})
    assert result["ok"] is True
    assert result["result"] == {"Y": [["1", "0", "-1", "-2"], ["0", "1", "3", "4"]]}
    assert result["status"] == "theorem"


def test_amplituhedron_point_with_a_moment_curve_z_gives_the_expected_rows():
    result = call_tool("amplituhedron_point", {"C": C_GR24, "Z": MOMENT_4x3})
    assert result["ok"] is True
    assert result["result"]["Y"] == [["-2", "-10", "-40"], ["8", "27", "95"]]


def test_amplituhedron_point_checks_hypotheses_unless_told_not_to():
    not_positive = [[1, 0, 1, 0], [0, 1, -1, 0]]
    checked = call_tool("amplituhedron_point", {"C": not_positive, "Z": MOMENT_4x3})
    assert checked["ok"] is False
    assert checked["error"] == "PositivityError"
    unchecked = call_tool("amplituhedron_point", {"C": not_positive, "Z": MOMENT_4x3, "check": False})
    assert unchecked["ok"] is True
    assert unchecked["status"] == "exact"


def test_ragged_matrices_are_structured_failures():
    outcome = call_tool("amplituhedron_point", {"C": [[1, 2], [3]], "Z": IDENTITY_4})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"


def test_membership_reports_inside_and_the_flip_sequence_as_plain_data():
    result = call_tool("membership", {"Y": C_GR24, "Z": IDENTITY_4, "m": 2})
    assert result["ok"] is True
    report = result["result"]
    assert report["inside"] is True
    assert report["k"] == 2 and report["m"] == 2
    assert report["required_flips"] == 2
    assert all(isinstance(x, str) for x in report["flip_sequence"])
    assert {"labels": [1, 2], "value": "2"} in report["boundary_brackets"]
    assert result["status"] == "theorem"


def test_membership_rejects_unsupported_values_of_m():
    outcome = call_tool("membership", {"Y": C_GR24, "Z": IDENTITY_4, "m": 3})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"


def test_boundary_bracket_values_list_cyclic_labels_with_values():
    result = call_tool("boundary_bracket_values", {"Y": C_GR24, "Z": IDENTITY_4, "m": 2})
    assert result["ok"] is True
    assert result["status"] == "exact"
    assert [entry["labels"] for entry in result["result"]] == [[1, 2], [2, 3], [3, 4], [4, 1]]
    assert [entry["value"] for entry in result["result"]] == ["2", "4", "1", "1"]


def test_cyclic_polytope_facets_of_a_pentagon_are_its_edges():
    result = call_tool("cyclic_polytope_facets", {"n": 5, "m": 2})
    assert result["ok"] is True
    assert result["status"] == "theorem"
    assert result["result"] == [[1, 2], [1, 5], [2, 3], [3, 4], [4, 5]]


def test_cyclic_polytope_facets_count_matches_the_closed_formula():
    facets = call_tool("cyclic_polytope_facets", {"n": 6, "m": 4})["result"]
    assert len(facets) == num_facets(6, 4) == 9
    assert all(len(facet) == 4 for facet in facets)


def test_triangulation_size_uses_the_status_of_each_formula():
    assert call_tool("triangulation_size", {"n": 5, "k": 2, "m": 1}) == {
        "ok": True,
        "result": 6,
        "status": "theorem",
        "tool": "triangulation_size",
    }
    assert call_tool("triangulation_size", {"n": 6, "k": 2, "m": 2})["result"] == 6
    m4 = call_tool("triangulation_size", {"n": 8, "k": 2, "m": 4})
    assert m4["result"] == 20
    assert m4["status"] == "conjectural"


def test_triangulation_size_rejects_impossible_shapes():
    outcome = call_tool("triangulation_size", {"n": 4, "k": 2, "m": 3})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"


def test_every_tree_tool_is_declared_in_its_module():
    assert set(tt.__all__) == NAMES
    for name in NAMES:
        assert registered_tools()[name].module == tt.__name__
