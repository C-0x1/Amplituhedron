r"""Symbols of polylogarithms: formal sums of words in an alphabet of rational functions.

A word :math:`a_1 \otimes \dots \otimes a_w` stands for the iterated integral with kernels
:math:`d\log a_1, \dots, d\log a_w`; the symbol of :math:`\log x` is :math:`[x]` and that of
:math:`\mathrm{Li}_n(x)` is :math:`-[(1 - x) \otimes x \otimes \dots \otimes x]`.  Symbols are linear
in each entry with respect to multiplication of letters, and constant letters are dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import to_fraction

__all__ = [
    "Symbol",
    "alphabet",
    "clip_last",
    "expand_letters",
    "is_integrable",
    "shuffle",
    "symbol_li",
    "symbol_log",
    "symbol_of_rogers_five_term",
    "symbol_product",
]

Word = tuple[Any, ...]


class Symbol:
    """A formal sum of words with rational coefficients.

    Parameters
    ----------
    terms
        Coefficients keyed by words (tuples of sympy expressions); zero coefficients are dropped.

    References
    ----------
    [GoncharovEtAl2010]

    Examples
    --------
    >>> import sympy
    >>> x = sympy.Symbol("x")
    >>> symbol_li(2, x)
    Symbol(-1 [1 - x | x])
    """

    __hash__ = None  # type: ignore[assignment]

    def __init__(self, terms: Mapping[Word, Any] | None = None) -> None:
        cleaned: dict[Word, Fraction] = {}
        for word, value in (terms or {}).items():
            key = tuple(sympy.sympify(letter) for letter in word)
            total = cleaned.get(key, Fraction(0)) + to_fraction(value)
            if total == 0:
                cleaned.pop(key, None)
            else:
                cleaned[key] = total
        self.terms = cleaned

    @property
    def weight(self) -> int | None:
        """The common length of the words (``None`` for the zero symbol or mixed lengths)."""
        lengths = {len(word) for word in self.terms}
        return lengths.pop() if len(lengths) == 1 else None

    def is_zero(self) -> bool:
        """Return ``True`` when there are no terms."""
        return not self.terms

    def __add__(self, other: Symbol) -> Symbol:
        out: dict[Word, Fraction] = dict(self.terms)
        for word, c in other.terms.items():
            out[word] = out.get(word, Fraction(0)) + c
        return Symbol(out)

    def __neg__(self) -> Symbol:
        return Symbol({word: -c for word, c in self.terms.items()})

    def __sub__(self, other: Symbol) -> Symbol:
        return self + (-other)

    def __mul__(self, factor: Any) -> Symbol:
        f = to_fraction(factor)
        return Symbol({word: f * c for word, c in self.terms.items()})

    __rmul__ = __mul__

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Symbol):
            return self.terms == other.terms
        if other == 0:
            return self.is_zero()
        return NotImplemented

    def __repr__(self) -> str:
        if not self.terms:
            return "Symbol(0)"
        parts = [
            f"{c} [{' | '.join(str(a) for a in word)}]" for word, c in sorted(self.terms.items(), key=str)
        ]
        return "Symbol(" + " + ".join(parts) + ")"


def symbol_log(x: Any) -> Symbol:
    """The symbol ``[x]`` of ``log x``."""
    return Symbol({(sympy.sympify(x),): 1})


def symbol_li(n: int, x: Any) -> Symbol:
    r"""The symbol :math:`-[(1 - x) \otimes x \otimes \dots \otimes x]` of :math:`\mathrm{Li}_n(x)`."""
    if n < 1:
        raise ValidationError(f"need n >= 1, got {n}")
    e = sympy.sympify(x)
    return Symbol({(1 - e, *([e] * (n - 1))): -1})


def shuffle(a: Sequence[Any], b: Sequence[Any]) -> Symbol:
    """The shuffle product of two words: the sum of all interleavings that keep both orders.

    Examples
    --------
    >>> import sympy
    >>> x, y = sympy.symbols("x y")
    >>> len(shuffle((x,), (y,)).terms)
    2
    """

    def words(u: Word, v: Word) -> list[Word]:
        if not u or not v:
            return [u + v]
        return [(u[0], *w) for w in words(u[1:], v)] + [(v[0], *w) for w in words(u, v[1:])]

    out = Symbol()
    for word in words(tuple(a), tuple(b)):
        out = out + Symbol({word: 1})
    return out


def symbol_product(s1: Symbol, s2: Symbol) -> Symbol:
    """The symbol of a product of two functions (bilinear extension of the shuffle product)."""
    out = Symbol()
    for w1, c1 in s1.terms.items():
        for w2, c2 in s2.terms.items():
            out = out + shuffle(w1, w2) * (c1 * c2)
    return out


def _factors(letter: Any) -> list[tuple[Any, int]]:
    """Irreducible factors of a letter with exponents; constants are dropped and signs normalised."""
    numerator, denominator = sympy.fraction(sympy.cancel(sympy.together(letter)))
    out: dict[Any, int] = {}
    for expr, sign in ((numerator, 1), (denominator, -1)):
        for factor, power in sympy.factor_list(expr)[1]:
            if not factor.free_symbols:
                continue
            canonical = -factor if sympy.expand(factor).could_extract_minus_sign() else factor
            key = sympy.expand(canonical)
            out[key] = out.get(key, 0) + sign * int(power)
    return [(f, e) for f, e in out.items() if e != 0]


def expand_letters(sym: Symbol) -> Symbol:
    r"""Split every letter into its irreducible factors.

    :math:`[\dots \otimes ab \otimes \dots] = [\dots \otimes a \otimes \dots]
    + [\dots \otimes b \otimes \dots]`.

    Every letter is factored into irreducible polynomials; numerical factors (including
    :math:`-1`) are dropped, and each factor is normalised to a fixed overall sign.
    """
    out = Symbol()
    for word, c in sym.terms.items():
        partial: list[tuple[Word, Fraction]] = [((), c)]
        for letter in word:
            partial = [((*w, f), k * e) for w, k in partial for f, e in _factors(letter)]
        for w, k in partial:
            out = out + Symbol({w: k})
    return out


def alphabet(sym: Symbol) -> list[Any]:
    """The distinct letters of a symbol, sorted by their text."""
    letters = {letter for word in sym.terms for letter in word}
    return sorted(letters, key=str)


def clip_last(sym: Symbol) -> dict[Any, Symbol]:
    """Group a symbol by its last entry: ``last letter -> symbol of the remaining entries``.

    This is the total derivative: the coefficient of ``d log(last letter)``.
    """
    out: dict[Any, Symbol] = {}
    for word, c in sym.terms.items():
        if not word:
            raise ValidationError("a word of weight zero has no last entry")
        out[word[-1]] = out.get(word[-1], Symbol()) + Symbol({word[:-1]: c})
    return {letter: s for letter, s in out.items() if not s.is_zero()}


def is_integrable(sym: Symbol) -> bool:
    r"""Test the integrability condition in every pair of adjacent entries.

    For each position :math:`i` and each choice of the other entries, the two-form
    :math:`\sum c\; d\log a_i \wedge d\log a_{i+1}` must vanish.  Symbols in a single variable
    are always integrable.
    """
    expanded = expand_letters(sym)
    variables = sorted({v for letter in alphabet(expanded) for v in letter.free_symbols}, key=str)
    weight = expanded.weight
    if expanded.is_zero() or len(variables) < 2:
        return True
    if weight is None:
        raise ValidationError("integrability is defined for symbols of uniform weight")
    for i in range(weight - 1):
        groups: dict[Word, list[tuple[Any, Any, Fraction]]] = {}
        for word, c in expanded.terms.items():
            groups.setdefault(word[:i] + word[i + 2 :], []).append((word[i], word[i + 1], c))
        for entries in groups.values():
            for p in range(len(variables)):
                for q in range(p + 1, len(variables)):
                    total = sympy.Integer(0)
                    for a, b, c in entries:
                        wedge = sympy.diff(a, variables[p]) * sympy.diff(b, variables[q])
                        wedge -= sympy.diff(a, variables[q]) * sympy.diff(b, variables[p])
                        total += sympy.Rational(c.numerator, c.denominator) * wedge / (a * b)
                    if sympy.cancel(sympy.together(total)) != 0:
                        return False
    return True


def symbol_of_rogers_five_term() -> Symbol:
    r"""The symbol of the five-term combination of Rogers dilogarithms in ``x`` and ``y``.

    The symbol of :math:`L(z)` is :math:`\tfrac12 ([z \otimes (1-z)] - [(1-z) \otimes z])`.  The returned
    symbol becomes zero after :func:`expand_letters`.
    """
    x, y = sympy.symbols("x y")

    def rogers(z: Any) -> Symbol:
        return Symbol({(z, 1 - z): Fraction(1, 2), (1 - z, z): Fraction(-1, 2)})

    arguments = (x * y, x * (1 - y) / (1 - x * y), y * (1 - x) / (1 - x * y))
    total = rogers(x) + rogers(y)
    for z in arguments:
        total = total - rogers(z)
    return total
