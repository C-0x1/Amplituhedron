r"""Cauchy–Binet expansion of brackets and the positivity of boundary brackets.

For :math:`Y = C Z` multilinearity of the determinant gives

.. math:: \langle Y\, a_1 \dots a_m \rangle = \sum_{J} p_J(C)\, \langle J\, a_1 \dots a_m \rangle ,

a sum over the :math:`k`-subsets :math:`J` of columns.  When the labels form consecutive pairs
:math:`(i, i+1)` that do not wrap around, sorting :math:`J \cup \{a\}` costs an even permutation, so
every term is a product of a minor of :math:`C` and an ordered minor of :math:`Z`.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.core.validation import check_labels
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.tree.brackets import z_bracket

__all__ = [
    "boundary_bracket_terms_nonnegative",
    "bracket_from_expansion",
    "expand_bracket",
    "explain_positivity",
]

Term = tuple[Subset, Fraction, Fraction]


def expand_bracket(C: Any, Z: Any, labels: Iterable[int]) -> list[Term]:
    """The terms ``(J, p_J(C), <J labels>)`` of the expansion of ``<C Z, labels>``.

    Terms that vanish identically (``p_J(C) = 0`` or ``J`` meeting the labels) are left out.
    """
    A, B = to_exact(C), to_exact(Z)
    labs = check_labels(labels, len(B))
    used = set(labs)
    terms: list[Term] = []
    for J, p in maximal_minors(A).items():
        if p != 0 and not used & set(J):
            terms.append((J, p, z_bracket(B, J + labs)))
    return terms


def bracket_from_expansion(C: Any, Z: Any, labels: Iterable[int]) -> Fraction:
    """The bracket ``<C Z, labels>`` computed as the sum of its Cauchy–Binet terms."""
    return sum((p * z for _J, p, z in expand_bracket(C, Z, labels)), Fraction(0))


def _boundary_labels(n: int, i: int, j: int | None) -> tuple[int, ...]:
    labels = (i, i + 1) if j is None else (i, i + 1, j, j + 1)
    if i < 1 or labels[-1] > n or (j is not None and j < i + 2):
        raise ValidationError(f"labels {labels} are not non-wrapping consecutive pairs in 1..{n}")
    return labels


def boundary_bracket_terms_nonnegative(C: Any, Z: Any, i: int, j: int | None = None) -> bool:
    r"""Check that every Cauchy–Binet term of a non-wrapping boundary bracket is non-negative.

    The bracket is :math:`\langle Y\, i\, i{+}1 \rangle`, or
    :math:`\langle Y\, i\, i{+}1\, j\, j{+}1 \rangle` when ``j`` is given.

    This holds whenever the minors of ``C`` are non-negative and ``Z`` is positive; it is the reason
    these brackets are non-negative on the amplituhedron.
    """
    n = len(to_exact(Z))
    return all(p * z >= 0 for _J, p, z in expand_bracket(C, Z, _boundary_labels(n, i, j)))


def explain_positivity(C: Any, Z: Any, labels: Iterable[int]) -> str:
    """A short text listing the terms of the expansion and their signs."""
    labs = tuple(labels)
    terms = expand_bracket(C, Z, labs)
    name = "<Y " + " ".join(str(a) for a in labs) + ">"
    total = sum((p * z for _J, p, z in terms), Fraction(0))
    lines = [f"{name} = sum of {len(terms)} term(s) p_J(C) * <J {' '.join(str(a) for a in labs)}> = {total}"]
    lines += [f"  J = {J}: {p} * {z} = {p * z}" for J, p, z in terms]
    negative = sum(1 for _J, p, z in terms if p * z < 0)
    lines.append("all terms are non-negative" if negative == 0 else f"{negative} term(s) are negative")
    return "\n".join(lines)
