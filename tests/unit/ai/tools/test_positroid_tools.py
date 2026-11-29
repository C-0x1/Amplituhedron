"""Positroid tools: cell of a matrix, cell description, counting, boundaries and representative matrices."""

from __future__ import annotations

from amplituhedron.ai.toolkit import call_tool, registered_tools
from amplituhedron.ai.tools import positroid_tools as pt
from amplituhedron.positroids.enumeration import f_vector

TOP_CELL_GR24 = [3, 4, 5, 6]
TP_POINT = [[1, 0, -1, -2], [0, 1, 3, 4]]
CELL_2_5_4_7 = [2, 5, 4, 7]

NAMES = {"cell_of_matrix", "cell_info", "count_cells", "cell_boundaries", "matrix_of_cell"}


def test_schemas_list_required_arguments_with_types():
    tools = registered_tools()
    assert set(tools) >= NAMES
    count = tools["count_cells"].parameters
    assert count["required"] == ["k", "n"]
    assert count["properties"]["n"]["type"] == "integer"
    window = tools["cell_info"].parameters
    assert window["required"] == ["window"]
    assert window["properties"]["window"]["type"] == "array"
    assert window["properties"]["window"]["items"] == {"type": "integer"}


def test_count_cells_of_gr24_is_33_and_matches_the_f_vector():
    result = call_tool("count_cells", {"k": 2, "n": 4})
    assert result == {"ok": True, "result": 33, "status": "exact", "tool": "count_cells"}
    assert sum(f_vector(2, 4)) == 33


def test_count_cells_rejects_invalid_shapes_without_raising():
    outcome = call_tool("count_cells", {"k": 2, "n": 1})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"
    assert call_tool("count_cells", {"k": "2", "n": 4})["ok"] is False


def test_cell_of_matrix_finds_the_top_cell_of_a_totally_positive_point():
    result = call_tool("cell_of_matrix", {"matrix": TP_POINT})
    assert result["ok"] is True
    assert result["result"]["window"] == TOP_CELL_GR24
    assert result["result"]["dimension"] == 4
    assert result["result"]["one_line"] == [3, 4, 1, 2]


def test_cell_of_matrix_reports_a_matrix_outside_the_nonnegative_grassmannian():
    outcome = call_tool("cell_of_matrix", {"matrix": [[1, 0, 1], [0, 1, -1]]})
    assert outcome["ok"] is False
    assert outcome["error"] == "PositivityError"


def test_matrix_of_cell_round_trips_through_cell_of_matrix():
    matrix = call_tool("matrix_of_cell", {"window": CELL_2_5_4_7})
    assert matrix["ok"] is True
    assert all(isinstance(x, str) for row in matrix["result"] for x in row)
    back = call_tool("cell_of_matrix", {"matrix": matrix["result"]})
    assert back["result"]["window"] == CELL_2_5_4_7


def test_cell_info_describes_the_combinatorics_of_a_cell():
    result = call_tool("cell_info", {"window": CELL_2_5_4_7})
    assert result["ok"] is True
    info = result["result"]
    assert info["dimension"] == 2
    assert info["affine"] == CELL_2_5_4_7
    assert info["one_line"] == [2, 1, 4, 3]
    assert info["loops"] == [] and info["coloops"] == []
    assert info["bridges"] == [[1, 2], [3, 4]]
    assert info["num_bases"] == 4
    assert len(info["boundaries"]) == 4
    assert {"necklace", "le_diagram"} <= set(info)


def test_cell_info_of_the_top_cell_has_four_boundaries():
    info = call_tool("cell_info", {"window": TOP_CELL_GR24})["result"]
    assert info["dimension"] == 4
    assert len(info["boundaries"]) == 4


def test_cell_info_rejects_a_window_that_is_not_an_affine_permutation():
    for window in ([0, 1, 2, 3], [1, 1, 1]):
        outcome = call_tool("cell_info", {"window": window})
        assert outcome["ok"] is False
        assert outcome["error"] == "ValidationError"


def test_cell_boundaries_lists_one_window_per_boundary_cell():
    result = call_tool("cell_boundaries", {"window": CELL_2_5_4_7})
    assert result["ok"] is True
    assert len(result["result"]) == 4
    assert all(len(window) == 4 for window in result["result"])


def test_every_positroid_tool_is_declared_in_its_module():
    assert set(pt.__all__) == NAMES
    for name in NAMES:
        assert registered_tools()[name].module == pt.__name__
