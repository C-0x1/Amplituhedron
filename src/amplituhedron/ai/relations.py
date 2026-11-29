"""Sparse linear relations among monomials of sampled values, found by exact linear algebra.

Given sampled values of named quantities, such as the Plucker coordinates of many totally positive
matrices, :func:`find_linear_relations` forms every monomial of a chosen degree and searches for
linear relations with at most ``max_terms`` monomials. A relation is a vector of rational
coefficients whose combination vanishes on every sampled row. The search is exact: the coefficients
come from Gaussian elimination over the rationals, and each relation is checked on every row
before it is reported.

A relation found on finitely many rows is a conjecture about the underlying variety, not a proof.
When there are fewer rows than twice the number of monomials, spurious relations become likely, and
the result says so. For Gr(2, 4), the degree-two monomials in the six Plucker coordinates satisfy the
single three-term Plucker relation ``p12 p34 - p13 p24 + p14 p23 = 0``, which the search recovers
from sampled matrices.

Examples
--------
>>> monomial_library(["a", "b"], 2)
[('a', 'a'), ('a', 'b'), ('b', 'b')]
>>> len(find_linear_relations({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8]}, max_terms=2).value)
3
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_fraction

__all__ = ["find_linear_relations", "monomial_library"]
__features__ = ("AI60",)


def monomial_library(names: Iterable[str], degree: int) -> list[tuple[str, ...]]:
    """All monomials of the given degree in the named variables, as sorted tuples of names.

    Examples
    --------
    >>> monomial_library(["p12", "p34"], 2)
    [('p12', 'p12'), ('p12', 'p34'), ('p34', 'p34')]
    """
    if degree < 1:
        raise ValidationError(f"degree must be at least 1, got {degree}")
    unique = sorted(set(names))
    if not unique:
        raise ValidationError("at least one variable name is needed")
    return list(itertools.combinations_with_replacement(unique, degree))


def _label(monomial: Sequence[str]) -> str:
    return "*".join(monomial)


def _nullspace(columns: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """A basis of the vectors ``c`` with ``sum_j c_j columns[j] = 0``, by exact Gauss-Jordan."""
    count = len(columns)
    rows = [[columns[j][i] for j in range(count)] for i in range(len(columns[0]))]
    pivots: list[int] = []
    rank = 0
    for col in range(count):
        pivot_row = next((i for i in range(rank, len(rows)) if rows[i][col] != 0), None)
        if pivot_row is None:
            continue
        rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
        lead = rows[rank][col]
        rows[rank] = [x / lead for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[rank], strict=True)]
        pivots.append(col)
        rank += 1
        if rank == len(rows):
            break
    basis: list[list[Fraction]] = []
    for free in (c for c in range(count) if c not in pivots):
        vector = [Fraction(0)] * count
        vector[free] = Fraction(1)
        for row, pivot_col in enumerate(pivots):
            vector[pivot_col] = -rows[row][free]
        basis.append(vector)
    return basis


def find_linear_relations(
    table: Mapping[str, Sequence[Any]],
    max_terms: int = 3,
    *,
    degree: int = 2,
) -> Result[list[dict[str, Any]]]:
    """Exact linear relations among the degree-``degree`` monomials of the columns of ``table``.

    Parameters
    ----------
    table
        Maps each variable name to its sampled values, one per row; all columns have the same
        length.
    max_terms
        Largest number of monomials allowed in one relation.
    degree
        Degree of the monomials.

    Returns
    -------
    Result
        A list of relations, each a dictionary with ``terms`` (monomial label to rational
        coefficient, normalised so that the first coefficient is one), ``size`` and
        ``verified_rows``. Identically zero monomials are reported as relations of size one. The
        provenance records the number of rows and monomials and any warning about the sample size.

    Examples
    --------
    >>> find_linear_relations({"a": [1, 2, 3], "b": [1, 0, 1]}, max_terms=2).value
    []
    """
    if max_terms < 1:
        raise ValidationError(f"max_terms must be at least 1, got {max_terms}")
    names = sorted(table)
    if not names:
        raise ValidationError("the table has no variables")
    values = {name: [to_fraction(x) for x in table[name]] for name in names}
    lengths = {len(column) for column in values.values()}
    if len(lengths) != 1 or 0 in lengths:
        raise ValidationError("every variable needs the same positive number of sampled values")
    (rows,) = lengths
    library = monomial_library(names, degree)
    columns = [[_product([values[v][i] for v in monomial]) for i in range(rows)] for monomial in library]
    zero = [j for j, column in enumerate(columns) if all(x == 0 for x in column)]
    live = [j for j in range(len(library)) if j not in zero]
    relations: list[dict[str, Any]] = [
        {"terms": {_label(library[j]): Fraction(1)}, "size": 1, "verified_rows": rows} for j in zero
    ]
    degenerate = 0
    for size in range(2, max_terms + 1):
        for combo in itertools.combinations(live, size):
            basis = _nullspace([columns[j] for j in combo])
            if not basis:
                continue
            if len(basis) > 1:
                degenerate += 1
                continue
            vector = basis[0]
            if any(c == 0 for c in vector):
                continue
            coefficients = [c / vector[0] for c in vector]
            if not all(
                sum(coefficients[t] * columns[combo[t]][i] for t in range(size)) == 0 for i in range(rows)
            ):  # pragma: no cover - the nullspace is exact, so every row already vanishes
                continue
            terms = {_label(library[j]): coefficients[t] for t, j in enumerate(combo)}
            relations.append({"terms": terms, "size": size, "verified_rows": rows})
    warning = None
    if rows < 2 * len(library):
        warning = "fewer rows than twice the number of monomials; spurious relations are possible"
    provenance = Provenance(
        Status.CONJECTURAL,
        "exact nullspace over selected monomials, verified on every sampled row",
        assumptions=("the sampled rows are representative of the variety",),
        details={
            "rows": rows,
            "monomials": len(library),
            "zero_monomials": [_label(library[j]) for j in zero],
            "degenerate_subsets": degenerate,
            "warning": warning,
        },
    )
    return Result(relations, provenance)


def _product(factors: Sequence[Fraction]) -> Fraction:
    result = Fraction(1)
    for factor in factors:
        result *= factor
    return result
