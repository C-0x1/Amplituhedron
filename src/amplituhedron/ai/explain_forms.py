"""Explanations of canonical forms: the polygon form and the singularities of a rational expression.

The laboratory computes the facts first: the edges of the polygon, the spurious poles of its fan, the degree
of its adjoint, the adjoint at the centroid of the vertices, and the irreducible factors of a denominator with
their multiplicities. The model writes the explanation from those facts alone.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> client = mock_client(["The polygon has degree 1 adjoint."])
>>> square = [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]
>>> explain_polygon_form(square, client=client).feature
'AI23'
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.forms.adjoint import adjoint_degree, adjoint_value
from amplituhedron.forms.polytope import spurious_poles
from amplituhedron.forms.symbolic import denominator_factors

__all__ = ["EXPLAIN_FORM_PROMPT", "explain_polygon_form", "explain_singularities"]
__features__ = ("AI23",)

EXPLAIN_FORM_PROMPT = register_prompt(
    PromptTemplate(
        "explain-form",
        "1",
        "Explain the mathematical object below to a researcher in short paragraphs. Use only the computed "
        "facts listed here; add no numbers and no claims that are not in the list, and cite no sources.\n\n"
        "Object: {{subject}}\n\nComputed facts:\n{{facts}}",
    )
)
"""The shared prompt template of the explanations of this module."""


def _record(name: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments, "result": result}


def _subset(labels: Subset) -> str:
    return "{" + ",".join(str(label) for label in labels) + "}"


def _lines(facts: Sequence[tuple[str, str]]) -> str:
    return "\n".join(f"- {label} {value}" for label, value in facts)


def explain_polygon_form(Z: Any, client: SupportsComplete | None = None) -> AIResult:
    """Explain the polygon form of a convex polygon through its edges, spurious poles, adjoint and centroid.

    Parameters
    ----------
    Z
        The vertices of the polygon as rows ``(1, x, y)``, in cyclic order.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The explanation, labelled by the computations it repeats.

    Raises
    ------
    DimensionError
        If the rows are not of the form ``(1, x, y)`` or there are fewer than three of them.
    """
    B = to_exact(Z)
    n = len(B)
    edges = [(i, i % n + 1) for i in range(1, n + 1)]
    poles = spurious_poles(B)
    degree = adjoint_degree(B)
    centre_x = sum(Fraction(row[1]) for row in B) / n
    centre_y = sum(Fraction(row[2]) for row in B) / n
    value = adjoint_value((Fraction(1), centre_x, centre_y), B)
    facts = [
        ("vertices", str(n)),
        ("edges", ", ".join(_subset(edge) for edge in edges)),
        ("spurious poles", ", ".join(_subset(p) for p in poles) or "none"),
        ("adjoint degree", str(degree)),
        ("adjoint value at the centroid", str(value)),
    ]
    evidence = [
        _record("spurious_poles", {"vertices": n}, [list(p) for p in poles]),
        _record("adjoint_degree", {"vertices": n}, degree),
        _record("adjoint_value", {"centroid": [str(centre_x), str(centre_y)]}, str(value)),
    ]
    return run_copilot(
        "AI23",
        EXPLAIN_FORM_PROMPT.name,
        {"subject": f"the polygon form of a convex polygon with {n} vertices", "facts": _lines(facts)},
        client=client,
        evidence=evidence,
    )


def explain_singularities(
    expr: Any, variables: Sequence[str], client: SupportsComplete | None = None
) -> AIResult:
    """Explain where a rational expression is singular, from the factors of its reduced denominator.

    Parameters
    ----------
    expr
        A sympy expression, or a string that is read with the given variables.
    variables
        The names of the variables, for example ``["x", "y"]``.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The explanation, labelled by the computations it repeats.

    Raises
    ------
    ValidationError
        If no variable is given or a variable name is not an identifier.
    """
    names = list(variables)
    if not names or not all(isinstance(name, str) and name.isidentifier() for name in names):
        raise ValidationError("explain_singularities needs variable names that are identifiers")
    symbols = {name: sympy.Symbol(name) for name in names}
    if isinstance(expr, str):
        expr = sympy.sympify(expr, locals=symbols)
    factors = denominator_factors(expr)
    poles = [f"{sympy.sstr(factor)} = 0 with multiplicity {mult}" for factor, mult in factors]
    facts = [
        ("expression", sympy.sstr(expr)),
        ("number of distinct pole factors", str(len(factors))),
        ("poles", "; ".join(poles) or "none"),
    ]
    evidence = [
        _record(
            "denominator_factors",
            {"expression": sympy.sstr(expr)},
            [[sympy.sstr(factor), mult] for factor, mult in factors],
        )
    ]
    return run_copilot(
        "AI23",
        EXPLAIN_FORM_PROMPT.name,
        {"subject": f"a rational expression in {', '.join(names)}", "facts": _lines(facts)},
        client=client,
        evidence=evidence,
    )
