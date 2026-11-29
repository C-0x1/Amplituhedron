"""Tests of the request and response schemas of the REST API."""

from __future__ import annotations

from fractions import Fraction

import pytest

pytest.importorskip("fastapi")
pydantic = pytest.importorskip("pydantic")

from amplituhedron.server.schemas import (  # noqa: E402
    AmplitudeIn,
    ApiResult,
    AskIn,
    CellIn,
    FormIn,
    MatrixIn,
    MembershipIn,
    error_body,
    ok_body,
    parse_number,
    wire,
)


def test_matrix_accepts_integers_and_fraction_strings():
    matrix = MatrixIn(rows=[[1, "-1/2"], ["3/4", 0]])
    assert matrix.exact() == [[Fraction(1), Fraction(-1, 2)], [Fraction(3, 4), Fraction(0)]]


def test_matrix_rejects_ragged_rows_and_bad_entries():
    with pytest.raises(pydantic.ValidationError):
        MatrixIn(rows=[[1], [1, 2]])
    with pytest.raises(pydantic.ValidationError):
        MatrixIn(rows=[["one", 2]])
    with pytest.raises(pydantic.ValidationError):
        MatrixIn(rows=[[1.5, 2]])


def test_parse_number_is_exact_and_rejects_booleans():
    assert parse_number(" 6/8 ") == Fraction(3, 4)
    with pytest.raises(ValueError):
        parse_number(True)
    with pytest.raises(ValueError):
        parse_number("1/0")


def test_cell_window_must_have_n_entries():
    assert CellIn(k=2, n=4, window=[3, 4, 5, 6]).affine().values == (3, 4, 5, 6)
    with pytest.raises(pydantic.ValidationError):
        CellIn(k=2, n=5, window=[3, 4, 5, 6])


def test_membership_and_form_models_check_their_shapes():
    membership = MembershipIn(n=5, k=2, m=2, Y={"rows": [[1, 2, 3, 4], [0, 1, 2, 3]]})
    assert membership.Z is None and membership.m == 2
    with pytest.raises(pydantic.ValidationError):
        FormIn(points=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], at=[0, 0])
    with pytest.raises(pydantic.ValidationError):
        FormIn(points=[[0, 0], [1, 0]], at=[0, 0])


def test_ask_and_amplitude_models_have_bounds():
    assert AskIn(question="how many cells?").max_steps == 8
    with pytest.raises(pydantic.ValidationError):
        AskIn(question="")
    with pytest.raises(pydantic.ValidationError):
        AmplitudeIn(n=4, i=2, j=2)
    assert AmplitudeIn(n=4, i=1, j=3).seed == 0


def test_wire_encodes_fractions_index_sets_and_tuples():
    encoded = wire({(1, 2): Fraction(3, 2), "window": (3, 4, 5, 6), "none": None})
    assert encoded == {"1,2": "3/2", "window": [3, 4, 5, 6], "none": None}


def test_envelopes_have_the_documented_fields():
    assert ok_body({"count": 33}, status="exact", references=["Williams2005"]) == {
        "ok": True,
        "result": {"count": 33},
        "status": "exact",
        "references": ["Williams2005"],
    }
    assert error_body("ValidationError", "bad matrix") == {
        "ok": False,
        "error": "ValidationError",
        "message": "bad matrix",
    }
    assert ApiResult(result={"x": 1}, status="theorem").model_dump()["ok"] is True
