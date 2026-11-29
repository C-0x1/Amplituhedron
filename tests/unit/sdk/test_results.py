"""Tests of the result summaries returned by the SDK facade."""

from __future__ import annotations

import dataclasses
import json
from fractions import Fraction

import pytest

from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.serialization import from_jsonable, to_jsonable
from amplituhedron.core.status import Provenance, Status
from amplituhedron.physics.kinematics import four_point_example
from amplituhedron.sdk.lab import Lab
from amplituhedron.sdk.results import (
    AmplitudeValue,
    CellSummary,
    FormValue,
    MembershipSummary,
    PositivitySummary,
)

PROVENANCE = Provenance(Status.THEOREM, "a stated method", references=("Postnikov2006",))


def _summaries() -> list[object]:
    """One summary of every kind, produced by the laboratory on a seeded example."""
    lab = Lab(AmplituhedronParams(5, 2, 2), seed=4)
    C = lab.positive_matrix()
    Z = lab.external_data()
    Y = lab.point(C, Z)
    return [
        lab.positivity(C),
        lab.cell_summary(lab.cell(C)),
        lab.membership(Y, Z),
        lab.canonical_function(Y, Z),
        lab.amplitude(four_point_example(), (1, 1, -1, -1)),
    ]


def test_every_summary_is_a_frozen_dataclass_of_its_kind():
    kinds = [PositivitySummary, CellSummary, MembershipSummary, FormValue, AmplitudeValue]
    summaries = _summaries()
    assert [type(s) for s in summaries] == kinds
    for summary in summaries:
        assert dataclasses.is_dataclass(summary)
        with pytest.raises(dataclasses.FrozenInstanceError):
            summary.provenance = PROVENANCE  # type: ignore[misc]


def test_to_dict_is_json_serialisable_and_keeps_the_status():
    for summary in _summaries():
        data = summary.to_dict()
        text = json.dumps(to_jsonable(data))
        restored = from_jsonable(json.loads(text))
        assert restored["provenance"]["status"] == summary.provenance.status.value
        assert restored["provenance"]["method"] == summary.provenance.method


def test_exact_values_round_trip_as_fractions():
    value = FormValue("omega_k1", Fraction(13, 18000), "A(n=5,k=1,m=2)", PROVENANCE)
    assert value.to_dict()["value"] == {"$frac": "13/18000"}
    assert from_jsonable(json.loads(json.dumps(to_jsonable(value.to_dict()))))["value"] == Fraction(13, 18000)


def test_tuples_are_encoded_and_decoded_as_tuples():
    summary = CellSummary(
        one_line=(3, 4, 5, 1, 2),
        k=2,
        n=5,
        dimension=6,
        length=0,
        loops=(),
        coloops=(),
        provenance=PROVENANCE,
    )
    restored = from_jsonable(json.loads(json.dumps(to_jsonable(summary.to_dict()))))
    assert restored["one_line"] == (3, 4, 5, 1, 2)
    assert restored["loops"] == ()


def test_markdown_tables_show_the_status_in_bold():
    for summary in _summaries():
        markdown = summary._repr_markdown_()
        assert markdown.startswith("### ")
        assert "| field | value |" in markdown
        assert f"**Status: {summary.provenance.status.value}.**" in markdown


def test_markdown_escapes_pipes_inside_cells():
    value = FormValue("omega_k1", Fraction(1, 2), "A|B", PROVENANCE)
    markdown = value._repr_markdown_()
    assert "| parameters | A\\|B |" in markdown
    for line in markdown.splitlines():
        if line.startswith("| ") and "---" not in line and "field" not in line:
            assert line.count(" | ") == 1


def test_markdown_reports_membership_in_words():
    lab = Lab(AmplituhedronParams(5, 2, 2), seed=4)
    C = lab.positive_matrix()
    Z = lab.external_data()
    Y = lab.point(C, Z)
    assert "| inside the amplituhedron | yes |" in lab.membership(Y, Z)._repr_markdown_()
    outside = [row[::-1] for row in Y]
    assert "| inside the amplituhedron | no |" in lab.membership(outside, Z)._repr_markdown_()


def test_amplitude_reports_its_number_of_points():
    amplitude = AmplitudeValue((1, 1, -1, -1), Fraction(-1, 6), PROVENANCE)
    assert amplitude.n == 4
    assert amplitude.to_dict()["n"] == 4
    assert "| points | 4 |" in amplitude._repr_markdown_()


def test_positivity_markdown_names_the_grassmannian():
    summary = PositivitySummary(
        classification="totally-positive",
        shape=(2, 5),
        num_minors=10,
        num_zero=0,
        smallest_nonzero_minor=Fraction(1, 7),
        violations=(),
        provenance=PROVENANCE,
    )
    markdown = summary._repr_markdown_()
    assert "| Gr(k, n) | Gr(2, 5) |" in markdown
    assert "| classification | totally-positive |" in markdown
    assert from_jsonable(summary.to_dict())["violations"] == ()
