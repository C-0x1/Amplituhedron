"""Science tools: canonical functions, amplitudes, cluster counts, benchmarks and the research catalogue."""

from __future__ import annotations

from amplituhedron.ai.toolkit import call_tool, registered_tools
from amplituhedron.ai.tools import science_tools as st
from amplituhedron.physics.benchmarks import list_benchmarks
from amplituhedron.research.theorems import load_statements

PENTAGON_Z = [[1, 0, 0], [1, 1, 1], [1, 2, 4], [1, 3, 9], [1, 4, 16]]
PENTAGON_Y = [15, 40, 130]
M2_Z = [[1, 0, 0, 0], [1, 1, 1, 1], [1, 2, 4, 8], [1, 3, 9, 27], [1, 4, 16, 64]]
M2_Y = [[-5, -20, -70, -254], [10, 30, 100, 354]]

NAMES = {
    "canonical_function_k1",
    "canonical_function_m2",
    "mhv_amplitude_value",
    "gluon_amplitude_value",
    "cluster_count",
    "run_benchmark_by_key",
    "lookup_reference",
    "lookup_statement",
}


def test_all_science_tools_are_registered_and_declared():
    assert set(registered_tools()) >= NAMES
    assert set(st.__all__) == NAMES
    for name in NAMES:
        assert registered_tools()[name].module == st.__name__


def test_schemas_of_the_numeric_tools():
    tools = registered_tools()
    k1 = tools["canonical_function_k1"].parameters
    assert k1["required"] == ["Y", "Z"]
    assert k1["properties"]["Y"]["type"] == "array"
    assert k1["properties"]["ref"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]
    mhv = tools["mhv_amplitude_value"].parameters
    assert mhv["required"] == ["n", "i", "j"]
    assert mhv["properties"]["order"]["anyOf"][0] == {"type": "array", "items": {"type": "integer"}}


def test_canonical_function_k1_gives_the_pentagon_value_with_theorem_status():
    result = call_tool("canonical_function_k1", {"Y": PENTAGON_Y, "Z": PENTAGON_Z})
    assert result == {"ok": True, "result": "13/18000", "status": "theorem", "tool": "canonical_function_k1"}


def test_canonical_function_k1_does_not_depend_on_the_reference_vertex():
    values = {
        call_tool("canonical_function_k1", {"Y": PENTAGON_Y, "Z": PENTAGON_Z, "ref": ref})["result"]
        for ref in (1, 2, 3, 4, 5)
    }
    assert values == {"13/18000"}


def test_canonical_function_k1_rejects_a_point_of_the_wrong_length():
    outcome = call_tool("canonical_function_k1", {"Y": [15, 40], "Z": PENTAGON_Z})
    assert outcome["ok"] is False
    assert outcome["error"] == "DimensionError"


def test_canonical_function_m2_matches_the_reference_value():
    result = call_tool("canonical_function_m2", {"Y": M2_Y, "Z": M2_Z})
    assert result["ok"] is True
    assert result["result"] == "11/4320000"
    assert result["status"] == "theorem"


def test_mhv_amplitude_value_is_reproducible_for_a_seed():
    first = call_tool("mhv_amplitude_value", {"n": 5, "i": 1, "j": 2, "seed": 7})
    again = call_tool("mhv_amplitude_value", {"n": 5, "i": 1, "j": 2, "seed": 7})
    assert first["ok"] is True
    assert first["status"] == "exact"
    assert isinstance(first["result"], str)
    assert first["result"] == again["result"]


def test_mhv_amplitude_value_rejects_too_few_particles():
    outcome = call_tool("mhv_amplitude_value", {"n": 3, "i": 1, "j": 2})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"


def test_gluon_amplitude_value_depends_on_the_helicities_and_the_seed():
    first = call_tool("gluon_amplitude_value", {"helicities": [-1, -1, 1, 1], "seed": 3})
    assert first["ok"] is True
    assert first["status"] == "exact"
    assert (
        first["result"]
        == call_tool("gluon_amplitude_value", {"helicities": [-1, -1, 1, 1], "seed": 3})["result"]
    )
    other = call_tool("gluon_amplitude_value", {"helicities": [-1, 1, -1, 1], "seed": 3})
    assert other["ok"] is True
    assert other["result"] != first["result"]


def test_gluon_amplitude_value_needs_at_least_four_particles():
    outcome = call_tool("gluon_amplitude_value", {"helicities": [1, 1, 1]})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"


def test_cluster_count_of_small_grassmannians():
    assert call_tool("cluster_count", {"k": 2, "n": 4}) == {
        "ok": True,
        "result": 2,
        "status": "exact",
        "tool": "cluster_count",
    }
    assert call_tool("cluster_count", {"k": 2, "n": 5})["result"] == 5


def test_run_benchmark_by_key_recomputes_a_stored_value():
    result = call_tool("run_benchmark_by_key", {"key": "pentagon-form"})
    assert result["ok"] is True
    report = result["result"]
    assert report["key"] == "pentagon-form"
    assert report["passed"] is True
    assert report["value"] == report["expected"] == "13/18000"


def test_run_benchmark_by_key_reports_unknown_keys_and_every_key_is_listed():
    outcome = call_tool("run_benchmark_by_key", {"key": "no-such-benchmark"})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"
    keys = {benchmark.key for benchmark in list_benchmarks()}
    assert "pentagon-form" in keys


def test_lookup_reference_returns_the_bibliographic_entry():
    result = call_tool("lookup_reference", {"key": "Gale1963"})
    assert result["ok"] is True
    entry = result["result"]
    assert entry["year"] == 1963
    assert entry["authors"] == ["D. Gale"]
    assert isinstance(entry["tags"], list)


def test_lookup_reference_reports_unknown_keys():
    outcome = call_tool("lookup_reference", {"key": "NoSuchAuthor2099"})
    assert outcome["ok"] is False
    assert outcome["error"] == "ValidationError"


def test_lookup_statement_carries_the_status_of_the_catalogue_entry():
    result = call_tool("lookup_statement", {"ident": "def.positroid-cell"})
    assert result["ok"] is True
    assert result["status"] == "theorem"
    assert result["result"]["kind"] == "definition"
    assert isinstance(result["result"]["references"], list)


def test_lookup_statement_maps_every_catalogue_status():
    statuses = {statement.status for statement in load_statements()}
    assert statuses <= set(st._STATEMENT_STATUS)
    conjectures = [s for s in load_statements() if s.status == "conjecture"]
    if conjectures:
        result = call_tool("lookup_statement", {"ident": conjectures[0].id})
        assert result["status"] == "conjectural"
