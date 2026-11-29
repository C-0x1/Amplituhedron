"""Explanations of the polygon form and of rational singularities: computed facts and graded replies."""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy

from amplituhedron.ai.explain_forms import explain_polygon_form, explain_singularities
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.forms.adjoint import adjoint_value

# A convex quadrilateral without parallel sides, so that its adjoint has degree n - 3 = 1.
QUAD = [[1, 0, 0], [1, 3, 0], [1, 2, 2], [1, 0, 1]]


def _prompt(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_polygon_prompt_lists_edges_degree_and_the_centroid_value():
    value = adjoint_value((Fraction(1), Fraction(5, 4), Fraction(3, 4)), QUAD)
    client = mock_client([f"The adjoint has degree 1 and value {value} at the centre."])
    result = explain_polygon_form(QUAD, client=client)
    prompt = _prompt(client)
    assert "vertices 4" in prompt
    assert "edges {1,2}, {2,3}, {3,4}, {4,1}" in prompt
    assert "adjoint degree 1" in prompt
    assert f"adjoint value at the centroid {value}" in prompt
    assert result.feature == "AI23"
    assert result.label is Label.VERIFIED


def test_polygon_reply_with_a_new_number_is_unverified():
    client = mock_client(["The adjoint has degree 9."])
    assert explain_polygon_form(QUAD, client=client).label is Label.UNVERIFIED


def test_polygon_form_rejects_rows_that_are_not_homogeneous_points():
    with pytest.raises(DimensionError):
        explain_polygon_form([[1, 0], [1, 1], [0, 1]], client=mock_client(["unused"]))


def test_singularities_prompt_lists_each_pole_with_its_multiplicity():
    x = sympy.Symbol("x")
    expr = 1 / ((x - 1) ** 2 * (x + 2))
    client = mock_client(["There is a double pole at x = 1."])
    result = explain_singularities(expr, ["x"], client=client)
    prompt = _prompt(client)
    assert "with multiplicity 2" in prompt
    assert "number of distinct pole factors 2" in prompt
    assert result.label is Label.VERIFIED
    assert result.evidence[0]["name"] == "denominator_factors"


def test_singularities_read_a_string_with_the_given_variables():
    client = mock_client(["The pole x = 1 has multiplicity 2."])
    result = explain_singularities("1/((x - 1)**2*(x + 2))", ["x"], client=client)
    assert "multiplicity 2" in _prompt(client)
    assert result.label is Label.VERIFIED


def test_singularities_reply_with_a_new_multiplicity_is_unverified():
    client = mock_client(["The pole has multiplicity 9."])
    result = explain_singularities("1/((x - 1)**2*(x + 2))", ["x"], client=client)
    assert result.label is Label.UNVERIFIED


def test_singularities_refuse_bad_variable_names():
    with pytest.raises(ValidationError):
        explain_singularities("1/x", ["not a name"], client=mock_client(["unused"]))
    with pytest.raises(ValidationError):
        explain_singularities("1/x", [], client=mock_client(["unused"]))
