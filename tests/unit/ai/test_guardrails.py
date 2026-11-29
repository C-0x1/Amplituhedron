"""Guardrails: stated numbers, supported numbers, grading and enforcement that never upgrades."""

from __future__ import annotations

from fractions import Fraction

import pytest

from amplituhedron.ai.guardrails import (
    canonical_number,
    check_numeric_claims,
    enforce,
    grade,
    numbers_in,
    supported_numbers,
)
from amplituhedron.ai.labels import AIResult, Label

COUNT = {
    "name": "count_cells",
    "arguments": {"k": 2, "n": 4},
    "result": {"ok": True, "result": 33, "status": "exact", "tool": "count_cells"},
}
FORM = {
    "name": "canonical_function_k1",
    "arguments": {"Y": [15, 40, 130]},
    "result": {"ok": True, "result": "13/18000", "status": "theorem", "tool": "canonical_function_k1"},
}
FAILED = {
    "name": "count_cells",
    "arguments": {"k": 9, "n": 4},
    "result": {"ok": False, "error": "ValidationError", "message": "need 0 <= k <= n", "tool": "count_cells"},
}
CONJECTURAL = {
    "name": "triangulation_size",
    "arguments": {"n": 8, "k": 2, "m": 4},
    "result": {"ok": True, "result": 20, "status": "conjectural", "tool": "triangulation_size"},
}
PASSAGE = {"kind": "passage", "name": "Postnikov2006", "title": "Total positivity", "score": 7.5}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("there are 33 cells and 5 facets", ["33", "5"]),
        ("Gr(2,4) has dimension 4", ["2", "4", "4"]),
        ("the value is 13/18000, roughly 0.000722", ["13/18000", "0.000722"]),
        ("written 13 / 18000 or 7.2e-4 or 7.22E-04", ["13/18000", "7.2e-4", "7.22E-04"]),
        ("it equals -2 and (-5)", ["2", "5"]),
        ("a 4-dimensional cell with 6 vertices.", ["4", "6"]),
        ("no numbers here", []),
        ("", []),
    ],
)
def test_numbers_in_finds_integers_decimals_and_fractions(text, expected):
    assert numbers_in(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "1. First\n2. Second\n3) Third\n(4) Fourth",
        "- 1. nested\n## 2. Heading\n> 3. quoted",
        "See Theorem 3.1, Step 2, Fig. 4, eq. 12, Table 6, p. 33 and Lemma 5.",
        "as shown in [Postnikov2006] and [ArkaniHamedTrnka2014]",
        "(Postnikov, 2006), [Karp and Williams 2019], Postnikov (2006), Knutson et al. (2013)",
        "arXiv:1312.2007, arXiv:1912.08222v2 and hep-th/0312171",
        "doi 10.1007/JHEP10(2014)030",
        "x_1, x_{12}, x^2, t^{10}, the (n-1)-st row, k+1 columns, version 1.2.3",
        "a 2D picture of a 3x3 minor in Gr24, model mock-1",
    ],
)
def test_numbers_in_ignores_notation_that_is_not_a_claim(text):
    assert numbers_in(text) == []


def test_numbers_that_merely_look_like_years_are_still_claims():
    assert numbers_in("Approximately 2000 cells (2006) and exactly 1848 faces") == ["2000", "2006", "1848"]
    assert numbers_in("Gr(2, 2006) is large") == ["2", "2006"]


def test_a_number_on_a_numbered_line_is_kept():
    assert numbers_in("1. The count is 33.\n2. The dimension is 4.") == ["33", "4"]


@pytest.mark.parametrize(
    ("token", "expected"),
    [("33", "33"), ("033", "33"), ("0.50", "1/2"), ("26/36", "13/18"), ("7.2e-4", "9/12500"), (-33, "33")],
)
def test_canonical_number_is_exact_and_unsigned(token, expected):
    assert canonical_number(token) == expected


def test_canonical_number_accepts_floats_and_fractions():
    assert canonical_number(0.1) == "1/10"
    assert canonical_number(Fraction(-6, 4)) == "3/2"


@pytest.mark.parametrize("token", ["1/0", "abc", "", "1/2/3", True, float("nan"), "inf"])
def test_canonical_number_rejects_what_is_not_a_number(token):
    with pytest.raises(ValueError, match="not a"):
        canonical_number(token)


def test_supported_numbers_cover_arguments_results_and_strings():
    supported = supported_numbers([COUNT, FORM])
    assert {"2", "4", "33", "15", "40", "130", "13/18000", "13", "18000"} <= supported
    assert "5" not in supported


def test_supported_numbers_include_decimal_roundings_of_fractions_and_floats():
    supported = supported_numbers([FORM, {"name": "ratio", "result": 3.14159}])
    for written in ("0.0007", "0.00072", "0.000722", "0.0007222", "7.2e-4", "7.22e-4"):
        assert canonical_number(written) in supported
    for written in ("3.14159", "3.1416", "3.14", "3.141", "3"):
        assert canonical_number(written) in supported
    assert canonical_number("0.00073") not in supported
    assert canonical_number("3.15") not in supported


def test_failed_calls_and_passages_support_nothing():
    assert supported_numbers([FAILED, PASSAGE]) == set()
    assert supported_numbers([]) == set()


def test_supported_numbers_read_plain_records_and_nested_data():
    record = {"name": "local", "f_vector": [1, 4, 10, 12, 6], "note": "sum is 33", "flag": True, "none": None}
    assert supported_numbers([record]) == {"1", "4", "10", "12", "6", "33"}
    nested = {"name": "t", "result": {"ok": True, "result": {"rows": [["1/2", 0]], "rank": 2}}}
    assert {"1/2", "0", "2", "1"} <= supported_numbers([nested])


def test_non_finite_values_in_evidence_are_skipped():
    assert supported_numbers([{"name": "x", "result": [float("nan"), float("inf"), 2]}]) == {"2"}
    assert supported_numbers([{"name": "x", "result": "the ratio 1/0 is undefined, 7 is fine"}]) == {"7"}


def test_roundings_of_values_above_ten_are_supported():
    supported = supported_numbers([{"name": "x", "result": "1257/40"}])
    for written in ("31.425", "31.43", "31.42", "31.4", "31", "30"):
        assert canonical_number(written) in supported
    assert canonical_number("31.5") not in supported


def test_check_numeric_claims_reports_the_unsupported_number():
    assert check_numeric_claims("there are 33 cells and 5 facets", [COUNT]) == ["5"]
    assert check_numeric_claims("there are 33 cells and 5 facets", [{"result": 33}]) == ["5"]


def test_check_numeric_claims_lists_each_number_once_in_order():
    text = "5 facets, 7 edges, again 5 facets and 33 cells, 1/0 too"
    assert check_numeric_claims(text, [COUNT]) == ["5", "7", "1/0"]


def test_equivalent_renderings_are_supported():
    assert check_numeric_claims("the form is 26/36000, about 0.00072", [FORM]) == []
    assert check_numeric_claims("the form is 13/18001", [FORM]) == ["13/18001"]


def test_without_evidence_every_number_is_unsupported():
    assert check_numeric_claims("Gr(2, 4) has 33 cells", []) == ["2", "4", "33"]


def test_grade_is_verified_only_when_every_number_is_supported():
    assert grade("there are 33 cells and 5 facets", [COUNT], []) is Label.UNVERIFIED
    assert grade("there are 33 cells", [COUNT], []) is Label.VERIFIED
    assert (
        grade("Gr(2, 4) has 33 positroid cells [Postnikov2006].", [COUNT], ["Postnikov2006"])
        is Label.VERIFIED
    )


def test_grade_is_cited_for_valid_citations_without_computation():
    assert grade("Positroids are classified in [Postnikov2006].", [], ["Postnikov2006"]) is Label.CITED
    assert grade("See [def.positroid-cell].", [PASSAGE], ["def.positroid-cell"]) is Label.CITED
    assert grade("See [Fake2020].", [], ["Fake2020"]) is Label.UNVERIFIED
    assert grade("See both.", [], ["Postnikov2006", "Fake2020"]) is Label.UNVERIFIED


def test_grade_without_evidence_or_citations_is_unverified():
    assert grade("Gr(2, 4) has 33 cells", [], []) is Label.UNVERIFIED
    assert grade("no numbers at all", [], []) is Label.UNVERIFIED
    assert grade("Gr(9, 4)?", [FAILED], []) is Label.UNVERIFIED


def test_grade_with_unsupported_numbers_is_unverified_even_with_citations():
    assert grade("33 cells and 5 facets [Postnikov2006]", [COUNT], ["Postnikov2006"]) is Label.UNVERIFIED


def test_an_unknown_citation_blocks_the_verified_label():
    assert grade("there are 33 cells [Fake2020]", [COUNT], ["Fake2020"]) is Label.UNVERIFIED
    checked = enforce(AIResult("there are 33 cells [Fake2020]", Label.VERIFIED, [COUNT], ["Fake2020"]))
    assert checked.label is Label.UNVERIFIED
    assert checked.warnings == ["unknown citation: Fake2020"]


def test_known_keys_replace_the_default_catalogue():
    assert grade("See [doc-7].", [], ["doc-7"], known_keys={"doc-7"}) is Label.CITED
    assert grade("See [Postnikov2006].", [], ["Postnikov2006"], known_keys={"doc-7"}) is Label.UNVERIFIED


def test_enforce_downgrades_and_explains():
    result = AIResult("there are 33 cells and 5 facets", Label.VERIFIED, evidence=[COUNT], feature="AI21")
    checked = enforce(result)
    assert checked.label is Label.UNVERIFIED
    assert checked.warnings == ["numbers without supporting computation: 5"]
    assert result.label is Label.VERIFIED and result.warnings == []
    assert checked.feature == "AI21"


def test_enforce_never_upgrades():
    supported = "there are 33 cells"
    for label in (Label.UNVERIFIED, Label.SPECULATIVE, Label.CITED):
        assert enforce(AIResult(supported, label, evidence=[COUNT])).label is label
    assert enforce(AIResult(supported, Label.VERIFIED, evidence=[COUNT])).label is Label.VERIFIED
    cited = AIResult("See [Postnikov2006].", Label.SPECULATIVE, citations=["Postnikov2006"])
    assert enforce(cited).label is Label.SPECULATIVE


def test_enforce_lowers_an_unjustified_cited_label():
    result = enforce(AIResult("See [Fake2020].", Label.CITED, citations=["Fake2020"]))
    assert result.label is Label.UNVERIFIED
    assert result.warnings == ["unknown citation: Fake2020"]


def test_enforce_reports_failed_calls_and_weak_evidence():
    result = enforce(AIResult("The count is 20.", Label.VERIFIED, evidence=[FAILED, CONJECTURAL]))
    assert result.label is Label.VERIFIED
    assert result.warnings == [
        "tool call failed: count_cells: need 0 <= k <= n",
        "evidence from triangulation_size has status conjectural",
    ]


def test_enforce_reads_plain_evidence_records():
    local = {"name": "local", "result": Fraction(13, 18000)}
    result = enforce(AIResult("The form is 13/18000.", Label.VERIFIED, evidence=[local, PASSAGE]))
    assert result.label is Label.VERIFIED
    assert result.warnings == []


def test_enforce_is_idempotent_and_keeps_existing_warnings():
    result = AIResult(
        "33 cells, 5 facets [Fake2020]", Label.VERIFIED, [COUNT], ["Fake2020"], warnings=["note"]
    )
    once = enforce(result)
    twice = enforce(once)
    assert once == twice
    assert once.warnings == [
        "note",
        "numbers without supporting computation: 5",
        "unknown citation: Fake2020",
    ]


def test_enforce_accepts_known_keys():
    result = AIResult("See [doc-7].", Label.CITED, citations=["doc-7"])
    assert enforce(result, known_keys={"doc-7"}).label is Label.CITED
    assert enforce(result).label is Label.UNVERIFIED
