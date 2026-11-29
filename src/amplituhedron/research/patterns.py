"""Pattern discovery in integer sequences: exact polynomial fits, binomial-type families and known tables.

Sequences are indexed from ``n = 1``: the first term is the value at ``n = 1``. Every fit is checked
exactly with rational arithmetic, and polynomial fits are verified on held-out terms that were not used to
interpolate. A pattern found in finitely many terms is a conjecture, so :func:`describe_sequence` reports
status ``conjectural`` unless the matched table entry names a statement in the theorem catalogue.

Examples
--------
>>> fit_polynomial([1, 4, 9, 16, 25, 36]).value.expression
'n**2'
>>> describe_sequence([3, 7, 15, 31]).value["pattern"]["description"]
'2**(n + 1) - 1'
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import comb
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.research.theorems import get_statement

__all__ = [
    "Polynomial",
    "describe_sequence",
    "difference_table",
    "fit_binomial_pattern",
    "fit_polynomial",
    "known_sequence",
]

_MIN_TERMS = 4
_NOTE = "a pattern in finitely many terms is evidence, not proof"


@dataclass(frozen=True)
class Polynomial:
    """A polynomial in ``n`` with exact rational coefficients, listed from the constant term upward.

    Examples
    --------
    >>> p = Polynomial((Fraction(0), Fraction(1, 2), Fraction(1)))
    >>> p.expression, p.predict(7)
    ('n**2 + (1/2)*n', Fraction(105, 2))
    """

    coefficients: tuple[Fraction, ...]

    @property
    def degree(self) -> int:
        """The highest power with a nonzero coefficient, or 0 for the zero polynomial."""
        return max((power for power, c in enumerate(self.coefficients) if c != 0), default=0)

    def predict(self, n: int | Fraction) -> Fraction:
        """The exact value at ``n``."""
        x = Fraction(n)
        return sum((c * x**power for power, c in enumerate(self.coefficients)), Fraction(0))

    @property
    def expression(self) -> str:
        """The polynomial as text, highest power first, for example ``"n**2"`` or ``"2*n + 1"``."""
        pieces: list[str] = []
        for power in range(len(self.coefficients) - 1, -1, -1):
            c = self.coefficients[power]
            if c == 0:
                continue
            magnitude = abs(c)
            variable = "" if power == 0 else ("n" if power == 1 else f"n**{power}")
            if power == 0:
                body = str(magnitude)
            elif magnitude == 1:
                body = variable
            else:
                number = str(magnitude) if magnitude.denominator == 1 else f"({magnitude})"
                body = f"{number}*{variable}"
            if not pieces:
                pieces.append(("-" if c < 0 else "") + body)
            else:
                pieces.append((" - " if c < 0 else " + ") + body)
        return "".join(pieces) if pieces else "0"


def _check_terms(seq: Sequence[int | Fraction]) -> list[Fraction]:
    if len(seq) < _MIN_TERMS:
        raise ValidationError(f"a pattern needs at least {_MIN_TERMS} terms, got {len(seq)}")
    if not all(isinstance(v, int | Fraction) and not isinstance(v, bool) for v in seq):
        raise ValidationError("sequence terms must be integers or fractions")
    return [Fraction(v) for v in seq]


def difference_table(seq: Sequence[int | Fraction]) -> list[list[Fraction]]:
    """Successive difference rows of a sequence, ending when a single value remains.

    Examples
    --------
    >>> [[int(v) for v in row] for row in difference_table([1, 4, 9, 16])]
    [[1, 4, 9, 16], [3, 5, 7], [2, 2], [0]]
    """
    rows = [[Fraction(v) for v in seq]]
    while len(rows[-1]) > 1:
        last = rows[-1]
        rows.append([b - a for a, b in zip(last, last[1:], strict=False)])
    return rows


def _solve(matrix: list[list[Fraction]]) -> list[Fraction]:
    """Gauss-Jordan elimination on an augmented square system, exactly."""
    size = len(matrix)
    for col in range(size):
        pivot = next(r for r in range(col, size) if matrix[r][col] != 0)
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        matrix[col] = [v / matrix[col][col] for v in matrix[col]]
        for row in range(size):
            if row != col and matrix[row][col] != 0:
                factor = matrix[row][col]
                matrix[row] = [a - factor * b for a, b in zip(matrix[row], matrix[col], strict=True)]
    return [matrix[i][size] for i in range(size)]


def _interpolate(xs: list[Fraction], ys: list[Fraction]) -> tuple[Fraction, ...]:
    size = len(xs)
    augmented = [[x**power for power in range(size)] + [y] for x, y in zip(xs, ys, strict=True)]
    return tuple(_solve(augmented))


def fit_polynomial(seq: Sequence[int | Fraction], max_degree: int | None = None) -> Result[Polynomial | None]:
    """The lowest-degree polynomial in ``n`` that reproduces the sequence, verified on held-out terms.

    The polynomial of degree ``d`` interpolates the first ``d + 1`` terms, then must reproduce every
    remaining term exactly. At least two terms are always held out, so ``d <= len(seq) - 3``.

    Parameters
    ----------
    seq:
        Terms at ``n = 1, 2, 3, ...``.
    max_degree:
        Largest degree to try; defaults to ``len(seq) - 3``.

    Returns
    -------
    Result
        Its value is a :class:`Polynomial`, or ``None`` when no degree up to the limit is verified.

    Raises
    ------
    ValidationError
        If the sequence is too short, has non-integer terms, or ``max_degree`` leaves no held-out terms.

    Examples
    --------
    >>> poly = fit_polynomial([1, 4, 9, 16, 25, 36]).value
    >>> poly.expression, poly.predict(7)
    ('n**2', Fraction(49, 1))
    """
    terms = _check_terms(seq)
    limit = len(terms) - 3
    if max_degree is None:
        max_degree = limit
    if not 0 <= max_degree <= limit:
        raise ValidationError(f"max_degree must be between 0 and {limit} for {len(terms)} terms")
    xs = [Fraction(i + 1) for i in range(len(terms))]
    found: Polynomial | None = None
    for degree in range(max_degree + 1):
        coefficients = _interpolate(xs[: degree + 1], terms[: degree + 1])
        candidate = Polynomial(coefficients)
        if all(candidate.predict(x) == y for x, y in zip(xs[degree + 1 :], terms[degree + 1 :], strict=True)):
            found = candidate
            break
    provenance = Provenance(
        status=Status.CONJECTURAL,
        method="exact rational interpolation with held-out verification",
        assumptions=(_NOTE, f"search over degrees 0 to {max_degree}"),
    )
    return Result(value=found, provenance=provenance)


def _power_text(exponent: int, offset: int) -> str:
    exp = "n" if exponent == 0 else f"n {'+' if exponent > 0 else '-'} {abs(exponent)}"
    base = f"2**({exp})" if exponent else "2**n"
    return base if offset == 0 else f"{base} - {offset}"


def _binomial_fn(a: int, b: int) -> Callable[[int], int]:
    return lambda n: comb(n + a, b)


def _power_fn(exponent: int, offset: int) -> Callable[[int], int]:
    return lambda n: 2 ** (n + exponent) - offset


def _catalan_fn(shift: int) -> Callable[[int], int]:
    return lambda n: comb(2 * (n + shift), n + shift) // (n + shift + 1)


def _narayana_fn(row: int) -> Callable[[int], int]:
    return lambda n: comb(row, n) * comb(row, n - 1) // row if 1 <= n <= row else 0


Family = tuple[str, dict[str, int], str, Callable[[int], int]]


def _families() -> list[Family]:
    families: list[Family] = []
    for a in range(4):
        for b in range(5):
            families.append(("binomial", {"a": a, "b": b}, f"C(n + {a}, {b})", _binomial_fn(a, b)))
    for exponent in range(-1, 3):
        for offset in range(4):
            families.append(
                (
                    "power-of-two",
                    {"exponent": exponent, "offset": offset},
                    _power_text(exponent, offset),
                    _power_fn(exponent, offset),
                )
            )
    for shift in (-1, 0, 1):
        label = f"Catalan(n + {shift})" if shift else "Catalan(n)"
        families.append(("catalan", {"shift": shift}, label, _catalan_fn(shift)))
    for row in range(1, 13):
        families.append(("narayana", {"row": row}, f"Narayana N({row}, n)", _narayana_fn(row)))
    return families


def fit_binomial_pattern(seq: Sequence[int | Fraction]) -> Result[dict[str, Any] | None]:
    """Match a sequence against binomial, power-of-two, Catalan and Narayana families.

    Each family is tried over a small parameter range, and every term must match exactly. The first match
    is returned; other matching descriptions are listed as alternatives.

    Returns
    -------
    Result
        Its value is ``None`` or a dictionary with ``family``, ``description``, ``parameters`` and
        ``alternatives``.

    Raises
    ------
    ValidationError
        If the sequence is too short or has non-integer terms.

    Examples
    --------
    >>> fit_binomial_pattern([1, 2, 5, 14, 42]).value["description"]
    'Catalan(n)'
    """
    terms = _check_terms(seq)
    matches: list[tuple[str, dict[str, int], str]] = []
    for family, parameters, description, function in _families():
        try:
            values = [Fraction(function(n)) for n in range(1, len(terms) + 1)]
        except (ValueError, ZeroDivisionError):
            continue
        if values == terms:
            matches.append((family, parameters, description))
    value: dict[str, Any] | None = None
    if matches:
        family, parameters, description = matches[0]
        value = {
            "family": family,
            "description": description,
            "parameters": parameters,
            "alternatives": [m[2] for m in matches[1:]],
        }
    provenance = Provenance(
        status=Status.CONJECTURAL,
        method="exact match against a fixed set of families",
        assumptions=(_NOTE,),
    )
    return Result(value=value, provenance=provenance)


_KNOWN: tuple[tuple[str, Callable[[int], int], tuple[str, ...], str | None], ...] = (
    ("squares", lambda n: n * n, (), None),
    ("cubes", lambda n: n**3, (), None),
    ("triangular numbers", lambda n: comb(n + 1, 2), (), None),
    ("powers of two", lambda n: 2**n, (), None),
    ("powers of two minus one", lambda n: 2**n - 1, ("Postnikov2006",), None),
    ("Catalan numbers", lambda n: comb(2 * n, n) // (n + 1), (), None),
)


def known_sequence(seq: Sequence[int | Fraction]) -> dict[str, Any] | None:
    """The table entry whose first terms equal the given sequence, or ``None``.

    Returns
    -------
    dict or None
        With ``name``, ``references`` (keys in the reference database) and ``theorem`` (an identifier from the
        theorem catalogue, or ``None``).

    Raises
    ------
    ValidationError
        If the sequence is too short or has non-integer terms.

    Examples
    --------
    >>> known_sequence([1, 2, 5, 14, 42])["name"]
    'Catalan numbers'
    """
    terms = _check_terms(seq)
    for name, function, references, theorem in _KNOWN:
        if [Fraction(function(n)) for n in range(1, len(terms) + 1)] == terms:
            return {"name": name, "references": list(references), "theorem": theorem}
    return None


def _catalogued_theorem(identifier: str | None) -> bool:
    if identifier is None:
        return False
    return get_statement(identifier).kind == "theorem"


def describe_sequence(seq: Sequence[int | Fraction]) -> Result[dict[str, Any]]:
    """Summarise a sequence: differences, polynomial fit, binomial-type family and table entry.

    The status is ``theorem`` only when the matched table entry names a statement that the theorem catalogue
    records as a theorem; otherwise it is ``conjectural``.

    Raises
    ------
    ValidationError
        If the sequence is too short or has non-integer terms.

    Examples
    --------
    >>> described = describe_sequence([3, 7, 15, 31])
    >>> described.value["pattern"]["description"], described.status.value
    ('2**(n + 1) - 1', 'conjectural')
    """
    terms = _check_terms(seq)
    polynomial = fit_polynomial(terms).value
    pattern = fit_binomial_pattern(terms).value
    known = known_sequence(terms)
    proved = known is not None and _catalogued_theorem(known["theorem"])
    summary_parts = [f"{len(terms)} terms"]
    if polynomial is not None:
        summary_parts.append(f"polynomial {polynomial.expression}")
    if pattern is not None:
        summary_parts.append(f"pattern {pattern['description']}")
    if known is not None:
        summary_parts.append(f"table entry {known['name']}")
    value: dict[str, Any] = {
        "terms": [str(t) for t in terms],
        "differences": [[str(v) for v in row] for row in difference_table(terms)],
        "polynomial": None
        if polynomial is None
        else {"expression": polynomial.expression, "degree": polynomial.degree},
        "pattern": pattern,
        "known": known,
        "summary": "; ".join(summary_parts) + f". {_NOTE.capitalize()}.",
    }
    provenance = Provenance(
        status=Status.THEOREM if proved else Status.CONJECTURAL,
        method="finite-sample pattern search over polynomials, binomial-type families and a table",
        assumptions=(_NOTE, "sequence index starts at n = 1"),
    )
    return Result(value=value, provenance=provenance)
