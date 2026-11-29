"""Text for computer-algebra systems: Mathematica, Macaulay2 and Sage.

Matrices become nested lists (Mathematica, Macaulay2 as ``matrix``, Sage as ``Matrix(QQ, ...)``), fractions
become ``a/b``, subsets and affine permutations become plain lists, and sympy expressions go through sympy's
own printers. Nothing here runs the target systems; the functions only produce source text. Parsing back is
offered for Mathematica through :func:`mathematica_roundtrip`.

Examples
--------
>>> from fractions import Fraction
>>> to_mathematica([[Fraction(1, 2), 0], [0, 1]])
'{{1/2, 0}, {0, 1}}'
>>> to_macaulay2([[Fraction(1, 2), 0], [0, 1]]).startswith("matrix {{")
True
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import sympy

from amplituhedron.core.errors import OptionalDependencyError, ValidationError
from amplituhedron.positroids.enumeration import enumerate_cells

__all__ = [
    "SYSTEMS",
    "export_cells",
    "mathematica_roundtrip",
    "to_macaulay2",
    "to_mathematica",
    "to_sage",
]

SYSTEMS: tuple[str, ...] = ("mathematica", "macaulay2", "sage")
_BRACKETS = {"mathematica": ("{", "}"), "macaulay2": ("{", "}"), "sage": ("[", "]")}
_CONVENTIONS = (
    "Matrices are nested lists, fractions are a/b, and each cell is listed by its affine "
    "permutation values f(1), ..., f(n)."
)
_HEADERS = {
    "mathematica": f"(* Amplituhedron export. {_CONVENTIONS} *)",
    "macaulay2": f"-- Amplituhedron export. {_CONVENTIONS}",
    "sage": f"# Amplituhedron export. {_CONVENTIONS}",
}


def _check_system(system: str) -> None:
    if system not in SYSTEMS:
        raise ValidationError(f"system must be one of {SYSTEMS}, got {system!r}")


def _sympy_text(expr: sympy.Basic, system: str) -> str:
    if system == "mathematica":
        return sympy.mathematica_code(expr)
    if system == "macaulay2":
        return str(expr).replace("**", "^")
    return str(expr)


def _scalar(x: Any, system: str) -> str:
    if isinstance(x, bool):
        raise ValidationError("booleans have no computer-algebra form here")
    if isinstance(x, Fraction):
        return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, sympy.Basic):
        return _sympy_text(x, system)
    raise ValidationError(f"no {system} form for {type(x).__name__}")


def _listing(items: Sequence[str], system: str) -> str:
    left, right = _BRACKETS[system]
    return left + ", ".join(items) + right


def _value(x: Any, system: str) -> str:
    if hasattr(x, "values") and not isinstance(x, list | tuple):
        x = tuple(x.values)
    if isinstance(x, list | tuple):
        return _listing([_value(item, system) for item in x], system)
    return _scalar(x, system)


def _is_matrix(obj: Any) -> bool:
    return isinstance(obj, list | tuple) and bool(obj) and all(isinstance(row, list | tuple) for row in obj)


def _render(obj: Any, system: str) -> str:
    _check_system(system)
    if _is_matrix(obj):
        if len({len(row) for row in obj}) != 1:
            raise ValidationError("matrix rows must have the same length")
        if system == "macaulay2":
            return "matrix " + _value(obj, system)
        if system == "sage":
            return "Matrix(QQ, " + _value(obj, system) + ")"
    if (
        system == "macaulay2"
        and isinstance(obj, list | tuple)
        and obj
        and all(isinstance(item, sympy.Basic) for item in obj)
    ):
        return "ideal(" + ", ".join(_sympy_text(item, system) for item in obj) + ")"
    if (
        system == "sage"
        and isinstance(obj, list | tuple)
        and obj
        and all(isinstance(i, sympy.Basic) for i in obj)
    ):
        return "ideal([" + ", ".join(_sympy_text(item, system) for item in obj) + "])"
    if isinstance(obj, sympy.Basic):
        return _sympy_text(obj, system)
    return _value(obj, system)


def to_mathematica(obj: Any) -> str:
    """Mathematica source for a matrix, subset, affine permutation, fraction or sympy expression.

    Raises
    ------
    ValidationError
        If the object has no Mathematica form in this module.

    Examples
    --------
    >>> to_mathematica((1, 3))
    '{1, 3}'
    """
    return _render(obj, "mathematica")


def to_macaulay2(obj: Any) -> str:
    """Macaulay2 source: ``matrix {{...}}`` over QQ, ``ideal(...)`` for lists of polynomials.

    Raises
    ------
    ValidationError
        If the object has no Macaulay2 form in this module.

    Examples
    --------
    >>> to_macaulay2((1, 3))
    '{1, 3}'
    """
    return _render(obj, "macaulay2")


def to_sage(obj: Any) -> str:
    """Sage source: ``Matrix(QQ, [[...]])``, Python lists for subsets and permutations, and ``ideal``.

    Raises
    ------
    ValidationError
        If the object has no Sage form in this module.

    Examples
    --------
    >>> to_sage((3, 4, 5, 6))
    '[3, 4, 5, 6]'
    """
    return _render(obj, "sage")


def mathematica_roundtrip(expr: sympy.Basic) -> sympy.Basic:
    """Write a sympy expression as Mathematica, parse it back, and return the parsed expression.

    Raises
    ------
    OptionalDependencyError
        If sympy's Mathematica parser cannot be imported.
    ValidationError
        If the argument is not a sympy expression.
    """
    if not isinstance(expr, sympy.Basic):
        raise ValidationError("mathematica_roundtrip expects a sympy expression")
    try:
        from sympy.parsing.mathematica import parse_mathematica
    except ImportError as exc:
        raise OptionalDependencyError("sympy's Mathematica parser is not available") from exc
    return parse_mathematica(sympy.mathematica_code(expr))


def export_cells(k: int, n: int, system: str, path: str | Path) -> Path:
    """Write every positroid cell of ``Gr>=0(k, n)`` as one list in the chosen syntax.

    The file starts with a comment that explains the conventions, then a single ``cells`` assignment.

    Raises
    ------
    ValidationError
        If the system is unknown or ``(k, n)`` is invalid.
    """
    _check_system(system)
    cells = [_value(cell.values, system) for cell in enumerate_cells(k, n)]
    listing = _listing(cells, system)
    ending = ";" if system == "mathematica" else ""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{_HEADERS[system]}\ncells = {listing}{ending}\n", encoding="utf-8")
    return target
