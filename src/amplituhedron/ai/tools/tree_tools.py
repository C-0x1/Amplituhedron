"""Tools for the amplituhedron A(n, k, m): points, membership, boundary brackets and triangulations.

A point of the amplituhedron is ``Y = C Z`` for a totally nonnegative ``k x n`` matrix ``C`` and a
positive ``n x (k + m)`` matrix ``Z``. Membership is decided by the open sign-flip test. Every answer
carries the status of the theorem or conjecture that justifies it.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.ai.toolkit import MatrixInput, exact_matrix, fraction_text, tool
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.tree.cyclic_polytope import gale_facets as _gale_facets
from amplituhedron.tree.invariants import triangulation_size as _triangulation_size
from amplituhedron.tree.mapping import image_point
from amplituhedron.tree.membership import boundary_brackets, membership_report

__all__ = [
    "amplituhedron_point",
    "boundary_bracket_values",
    "cyclic_polytope_facets",
    "membership",
    "triangulation_size",
]


def _rows(matrix: Any) -> list[list[str]]:
    return [[fraction_text(x) for x in row] for row in matrix]


def _plain_report(report: dict[str, Any]) -> dict[str, Any]:
    """Make a membership report JSON-friendly: labels become lists and rationals become strings."""
    brackets = report["boundary_brackets"]
    return {
        "inside": report["inside"],
        "k": report["k"],
        "m": report["m"],
        "orientation": report["orientation"],
        "boundary_brackets": [
            {"labels": list(key), "value": fraction_text(v)} for key, v in brackets.items()
        ],
        "nonpositive_boundary_brackets": [list(key) for key in report["nonpositive_boundary_brackets"]],
        "flip_sequence": [fraction_text(x) for x in report["flip_sequence"]],
        "var": report["var"],
        "var_bar": report["var_bar"],
        "required_flips": report["required_flips"],
    }


@tool()
def amplituhedron_point(C: MatrixInput, Z: MatrixInput, check: bool = True) -> Result[dict[str, Any]]:
    """Compute the amplituhedron point Y = C Z from a totally nonnegative C and a positive Z.

    Parameters
    ----------
    C
        The k x n matrix C as rows of integers or "p/q" strings; it must be totally nonnegative of full rank.
    Z
        The n x (k + m) matrix Z as rows of integers or "p/q" strings, with positive ordered minors.
    check
        When true, the hypotheses on C and Z are verified exactly before the product is formed.

    Returns
    -------
    dict
        The point ``Y`` as rows of "p/q" strings; the status names the justification.
    """
    outcome = image_point(exact_matrix(C), exact_matrix(Z), check)
    return outcome.map(lambda Y: {"Y": _rows(Y)})


@tool()
def membership(Y: MatrixInput, Z: MatrixInput, m: int) -> Result[dict[str, Any]]:
    """Decide by the sign-flip test whether Y lies in the interior of the amplituhedron A(n, k, m).

    Parameters
    ----------
    Y
        The k x (k + m) point as rows of integers or "p/q" strings.
    Z
        The n x (k + m) matrix Z used to define the amplituhedron.
    m
        The number of extra columns: 1, 2 or 4. The status is theorem for m = 1 and 2, conjectural for m = 4.

    Returns
    -------
    dict
        Whether the point is inside, the boundary brackets, the flip sequence and the sign-variation counts.
    """
    return membership_report(exact_matrix(Y), exact_matrix(Z), m).map(_plain_report)


@tool(status="exact")
def boundary_bracket_values(Y: MatrixInput, Z: MatrixInput, m: int) -> list[dict[str, Any]]:
    """List the boundary brackets of Y with respect to Z, each with its cyclic labels.

    Parameters
    ----------
    Y
        The k x (k + m) point as rows of integers or "p/q" strings.
    Z
        The n x (k + m) matrix Z as rows of integers or "p/q" strings.
    m
        The number of extra columns of the amplituhedron.

    Returns
    -------
    list
        One entry per bracket with ``labels`` (1-based) and ``value`` (a "p/q" string).
    """
    brackets = boundary_brackets(exact_matrix(Y), exact_matrix(Z), m)
    return [{"labels": list(key), "value": fraction_text(v)} for key, v in brackets.items()]


@tool(status="theorem")
def cyclic_polytope_facets(n: int, m: int) -> list[list[int]]:
    """List the facets of the cyclic polytope C(n, m) by Gale's evenness condition.

    Parameters
    ----------
    n
        The number of points on the moment curve.
    m
        The dimension of the polytope.

    Returns
    -------
    list
        Each facet as a sorted list of 1-based labels.
    """
    return [list(facet) for facet in _gale_facets(n, m)]


@tool()
def triangulation_size(n: int, k: int, m: int) -> Result[int]:
    """Count the cells of the standard triangulation of the amplituhedron A(n, k, m).

    Parameters
    ----------
    n
        The number of columns of C.
    k
        The number of rows of C.
    m
        The number of extra columns; the formulas are proved for m = 1 and m = 2 and conjectured for m = 4.

    Returns
    -------
    int
        The number of cells of the triangulation.
    """
    value = _triangulation_size(n, k, m)
    status = Status.THEOREM if m in (1, 2) else Status.CONJECTURAL
    return Result(value, Provenance(status, "standard triangulation count"))
