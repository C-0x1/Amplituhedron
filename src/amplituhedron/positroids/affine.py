r"""Bounded affine permutations, the canonical encoding of positroid cells.

A cell of the totally non-negative Grassmannian :math:`\mathrm{Gr}_{\ge 0}(k, n)` is stored as
:math:`f = (f(1), \dots, f(n))` with :math:`i \le f(i) \le i+n`, distinct residues modulo
:math:`n` and :math:`\sum_i (f(i) - i) = kn`.  Loops have :math:`f(i) = i`, coloops
:math:`f(i) = i + n`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from amplituhedron.core.errors import ValidationError

__all__ = ["AffinePermutation", "as_affine"]
__features__ = ("R10",)


@dataclass(frozen=True, order=True)
class AffinePermutation:
    r"""A bounded affine permutation.

    Parameters
    ----------
    values
        The window :math:`(f(1), \dots, f(n))`.

    Notes
    -----
    The dimension of the cell is :math:`k(n-k)` minus the number of inversions.

    References
    ----------
    [KnutsonLamSpeyer2013]

    Examples
    --------
    >>> f = AffinePermutation((2, 5, 4, 7))
    >>> f.k, f.dimension(), f.one_line()
    (2, 2, (2, 1, 4, 3))
    """

    values: tuple[int, ...]

    def __post_init__(self) -> None:
        values = tuple(int(v) for v in self.values)
        object.__setattr__(self, "values", values)
        n = len(values)
        if n == 0:
            raise ValidationError("an affine permutation needs at least one value")
        if any(not i + 1 <= v <= i + 1 + n for i, v in enumerate(values)):
            raise ValidationError(f"{values} violates i <= f(i) <= i + n")
        if len({v % n for v in values}) != n:
            raise ValidationError(f"{values} does not have distinct residues modulo {n}")
        if sum(v - (i + 1) for i, v in enumerate(values)) % n:
            raise ValidationError(f"{values}: the sum of f(i) - i is not divisible by n")

    @property
    def n(self) -> int:
        """Number of columns."""
        return len(self.values)

    @property
    def k(self) -> int:
        """Rank of the cell: the average of ``f(i) - i``."""
        return sum(v - (i + 1) for i, v in enumerate(self.values)) // self.n

    def __call__(self, i: int) -> int:
        """Value of the periodic extension ``f(i + n) = f(i) + n`` at any integer."""
        q, r = divmod(i - 1, self.n)
        return self.values[r] + q * self.n

    def length(self) -> int:
        """Number of inversions: pairs ``i < j`` with ``1 <= i <= n`` and ``f(i) > f(j)``."""
        n = self.n
        return sum(1 for i in range(1, n + 1) for j in range(i + 1, i + n) if self(i) > self(j))

    def dimension(self) -> int:
        """Dimension ``k (n - k) - length`` of the cell."""
        return self.k * (self.n - self.k) - self.length()

    def loops(self) -> list[int]:
        """Labels with ``f(i) = i`` (zero columns)."""
        return [i + 1 for i, v in enumerate(self.values) if v == i + 1]

    def coloops(self) -> list[int]:
        """Labels with ``f(i) = i + n`` (columns in every basis)."""
        return [i + 1 for i, v in enumerate(self.values) if v == i + 1 + self.n]

    def one_line(self) -> tuple[int, ...]:
        """The underlying permutation of ``1..n`` (values modulo ``n``)."""
        return tuple((v - 1) % self.n + 1 for v in self.values)

    def inverse(self) -> tuple[int, ...]:
        """The values ``g(1), ..., g(n)`` of the inverse of the periodic extension."""
        n = self.n
        g = [0] * n
        for i, v in enumerate(self.values, 1):
            q, r = divmod(v - 1, n)
            g[r] = i - q * n
        return tuple(g)

    @classmethod
    def top_cell(cls, k: int, n: int) -> AffinePermutation:
        """The top-dimensional cell ``f(i) = i + k``."""
        return cls(tuple(i + k for i in range(1, n + 1)))

    @classmethod
    def from_one_line(cls, pi: Sequence[int], coloops: Iterable[int] = ()) -> AffinePermutation:
        """Build from a permutation; fixed points are loops unless listed in ``coloops``."""
        n, marked = len(pi), set(coloops)
        values = []
        for i, p in enumerate(pi, 1):
            if p == i:
                values.append(i + n if i in marked else i)
            else:
                values.append(p if p > i else p + n)
        return cls(tuple(values))

    def to_latex(self) -> str:
        """LaTeX for the window notation."""
        return "[" + ",\\,".join(str(v) for v in self.values) + "]"


def as_affine(f: Any) -> AffinePermutation:
    """Accept an :class:`AffinePermutation` or a sequence of window values."""
    return f if isinstance(f, AffinePermutation) else AffinePermutation(tuple(f))
