r"""LaTeX text for matrices, subsets, affine permutations, brackets, expressions and tables.

The functions return strings; they do not compile anything. :func:`balanced` checks that braces and
``\begin``/``\end`` environments pair up, which catches most mistakes in generated source before a
document is compiled.

Examples
--------
>>> from fractions import Fraction
>>> print(matrix_to_latex([[Fraction(1, 2), 0], [0, 1]]))
\begin{pmatrix}
\frac{1}{2} & 0 \\
0 & 1
\end{pmatrix}
>>> balanced(matrix_to_latex([[1, 2]]))
True
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError

__all__ = [
    "affine_to_latex",
    "balanced",
    "bracket_to_latex",
    "expr_to_latex",
    "latex_document",
    "matrix_to_latex",
    "subset_to_latex",
    "table_to_latex",
]

_TEXT_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_ENVIRONMENT = re.compile(r"\\(begin|end)\{([^{}]+)\}")


def _entry(x: Any) -> str:
    if isinstance(x, bool):
        raise ValidationError("booleans have no LaTeX entry form")
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        sign = "-" if x < 0 else ""
        return f"{sign}\\frac{{{abs(x.numerator)}}}{{{x.denominator}}}"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.12g}"
    if isinstance(x, sympy.Basic):
        return sympy.latex(x)
    raise ValidationError(f"no LaTeX entry form for {type(x).__name__}")


def _text(s: str) -> str:
    return "".join(_TEXT_SPECIAL.get(ch, ch) for ch in s)


def _rectangular(rows: Sequence[Sequence[Any]]) -> None:
    if not rows:
        raise ValidationError("the matrix has no rows")
    if len({len(row) for row in rows}) != 1:
        raise ValidationError("all rows must have the same length")


def matrix_to_latex(M: Sequence[Sequence[Any]]) -> str:
    r"""A ``pmatrix`` environment with exact entries (fractions as ``\frac``).

    Raises
    ------
    ValidationError
        If the matrix is empty, ragged, or has an entry without a LaTeX form.
    """
    rows = [list(row) for row in M]
    _rectangular(rows)
    body = " \\\\\n".join(" & ".join(_entry(x) for x in row) for row in rows)
    return f"\\begin{{pmatrix}}\n{body}\n\\end{{pmatrix}}"


def subset_to_latex(I: Sequence[int]) -> str:
    r"""A subset of column labels as a set, for example ``\{1, 3\}``."""
    return "\\{" + ", ".join(str(i) for i in I) + "\\}"


def affine_to_latex(f: Any) -> str:
    """An affine permutation (or its window of values) as ``f = (f(1), ..., f(n))``."""
    values = tuple(f.values) if hasattr(f, "values") else tuple(f)
    if not values:
        raise ValidationError("an affine permutation needs at least one value")
    return "f = \\bigl(" + ", ".join(str(v) for v in values) + "\\bigr)"


def bracket_to_latex(labels: Sequence[Any], with_Y: bool = True) -> str:
    r"""A bracket ``\langle Y\, a\, b\, c\rangle`` (or without ``Y``) of labels.

    Raises
    ------
    ValidationError
        If no labels are given.
    """
    if not labels:
        raise ValidationError("a bracket needs at least one label")
    inner = " ".join(_text(str(label)) for label in labels)
    if with_Y:
        return f"\\langle Y\\, {inner}\\rangle"
    return f"\\langle {inner}\\rangle"


def expr_to_latex(expr: Any) -> str:
    """LaTeX for a sympy expression or a number, via sympy's printer.

    Raises
    ------
    ValidationError
        If the object is neither a sympy expression nor a number.
    """
    if isinstance(expr, sympy.Basic):
        return sympy.latex(expr)
    if isinstance(expr, int | float | Fraction) and not isinstance(expr, bool):
        return _entry(expr)
    raise ValidationError("expr_to_latex accepts sympy expressions and numbers")


def table_to_latex(rows: Sequence[Sequence[Any]]) -> str:
    """A booktabs table whose first row is the header; cell text is escaped.

    Raises
    ------
    ValidationError
        If there are no rows or the rows have different lengths.
    """
    cells = [[_text(str(c)) for c in row] for row in rows]
    _rectangular(cells)
    spec = "l" * len(cells[0])
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    lines.append(" & ".join(cells[0]) + " \\\\")
    lines.append("\\midrule")
    lines += [" & ".join(row) + " \\\\" for row in cells[1:]]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def latex_document(body: str, title: str) -> str:
    """A complete article around ``body``, with the title escaped and common packages loaded."""
    return "\n".join(
        [
            "\\documentclass[11pt]{article}",
            "\\usepackage{amsmath,booktabs}",
            f"\\title{{{_text(title)}}}",
            "\\date{}",
            "\\begin{document}",
            "\\maketitle",
            body,
            "\\end{document}",
            "",
        ]
    )


def balanced(latex: str) -> bool:
    r"""Whether braces and ``\begin``/``\end`` environments pair up in ``latex``.

    Escaped characters such as ``\{`` and ``\\`` are not counted as braces.

    Examples
    --------
    >>> balanced(r"\{ a \}")
    True
    >>> balanced(r"\begin{itemize} \item x")
    False
    """
    depth = 0
    i = 0
    while i < len(latex):
        if latex[i] == "\\":
            if latex.startswith(("\\begin{", "\\end{"), i):
                i += 1
                continue
            i += 2
            continue
        if latex[i] == "{":
            depth += 1
        elif latex[i] == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    if depth != 0:
        return False
    stack: list[str] = []
    for match in _ENVIRONMENT.finditer(latex):
        if match.group(1) == "begin":
            stack.append(match.group(2))
        elif not stack or stack.pop() != match.group(2):
            return False
    return not stack
