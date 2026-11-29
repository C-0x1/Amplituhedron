"""Tools for positive Grassmannians: Plücker coordinates, positivity, sampling, relations and determinants.

Matrices are given as lists of rows of integers or ``"p/q"`` strings. Every value is exact unless a tool says
otherwise, and every answer is returned as plain data with the status of the computation.
"""

from __future__ import annotations

from typing import Any, Literal

from amplituhedron.ai.toolkit import MatrixInput, exact_matrix, fraction_text, tool
from amplituhedron.grassmannian.exact_backend import det_fast
from amplituhedron.grassmannian.plucker import plucker_coordinates as _plucker
from amplituhedron.grassmannian.plucker import relation_violations
from amplituhedron.grassmannian.positivity import classify
from amplituhedron.grassmannian.sampling import sample_positive

__all__ = [
    "check_plucker_relations",
    "classify_positivity",
    "exact_determinant",
    "plucker_coordinates",
    "sample_positive_matrix",
]


@tool(status="exact")
def plucker_coordinates(matrix: MatrixInput) -> list[dict[str, Any]]:
    """Return all maximal minors (Plücker coordinates) of a k x n matrix.

    Parameters
    ----------
    matrix
        The k x n matrix as rows of integers or "p/q" strings, with k at most n.

    Returns
    -------
    list
        One entry per column subset, in lexicographic order, with ``columns`` (1-based) and ``value``.
    """
    coordinates = _plucker(exact_matrix(matrix))
    return [{"columns": list(subset), "value": fraction_text(value)} for subset, value in coordinates.items()]


@tool(status="exact")
def classify_positivity(matrix: MatrixInput) -> str:
    """Classify a k x n matrix as totally positive, totally nonnegative or not positive.

    Parameters
    ----------
    matrix
        The k x n matrix as rows of integers or "p/q" strings.

    Returns
    -------
    str
        One of "totally-positive", "totally-nonnegative" or "not-positive".
    """
    return classify(exact_matrix(matrix)).value


@tool(status="exact")
def sample_positive_matrix(
    k: int,
    n: int,
    method: Literal["cauchy", "moment", "bridge", "wide"] = "cauchy",
    seed: int | None = None,
) -> dict[str, Any]:
    """Sample one totally positive k x n matrix in the top cell of the positive Grassmannian.

    Parameters
    ----------
    k
        The number of rows, with 0 < k < n.
    n
        The number of columns.
    method
        The parameterisation used to draw the sample.
    seed
        Optional seed; the same seed gives the same matrix.

    Returns
    -------
    dict
        The matrix (as "p/q" strings), the method and the seed that was used.
    """
    sample = sample_positive(k, n, method=method, seed=seed)
    rows = [[fraction_text(x) for x in row] for row in sample.matrix]
    return {"matrix": rows, "method": sample.method, "seed": sample.seed}


@tool(status="exact")
def check_plucker_relations(matrix: MatrixInput) -> dict[str, Any]:
    """Count the Plücker relations that do not vanish on the minors of a k x n matrix.

    Parameters
    ----------
    matrix
        The k x n matrix as rows of integers or "p/q" strings.

    Returns
    -------
    dict
        ``satisfied`` (a boolean) and ``violations``, the number of relations that do not vanish.
    """
    C = exact_matrix(matrix)
    k, n = len(C), len(C[0])
    violations = relation_violations(_plucker(C), n, k)
    return {"satisfied": not violations, "violations": len(violations)}


@tool(status="exact")
def exact_determinant(matrix: MatrixInput) -> str:
    """Compute the exact determinant of a square matrix.

    Parameters
    ----------
    matrix
        The square matrix as rows of integers or "p/q" strings.

    Returns
    -------
    str
        The determinant as a "p/q" string, or an integer written without a denominator.
    """
    return fraction_text(det_fast(exact_matrix(matrix)))
