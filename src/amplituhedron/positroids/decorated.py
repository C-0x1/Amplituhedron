"""Decorated permutations: permutations whose fixed points are loops or coloops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.permutations import cycles, is_permutation
from amplituhedron.positroids.affine import AffinePermutation, as_affine

__all__ = ["DecoratedPermutation"]
__features__ = ("R10",)


@dataclass(frozen=True)
class DecoratedPermutation:
    """A permutation of ``1..n`` with a set of fixed points marked as coloops.

    Parameters
    ----------
    pi
        One-line notation.
    coloops
        Fixed points that are coloops; all other fixed points are loops.

    References
    ----------
    [Postnikov2006]

    Examples
    --------
    >>> d = DecoratedPermutation.from_affine((2, 5, 4, 7))
    >>> d.pi, sorted(d.anti_excedances())
    ((2, 1, 4, 3), [1, 3])
    """

    pi: tuple[int, ...]
    coloops: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "pi", tuple(self.pi))
        object.__setattr__(self, "coloops", frozenset(self.coloops))
        if not is_permutation(self.pi):
            raise ValidationError(f"{self.pi} is not a permutation")
        if any(self.pi[i - 1] != i for i in self.coloops):
            raise ValidationError("only fixed points can be coloops")

    @classmethod
    def from_affine(cls, f: Any) -> DecoratedPermutation:
        """Convert a bounded affine permutation."""
        g = as_affine(f)
        return cls(g.one_line(), frozenset(g.coloops()))

    def to_affine(self) -> AffinePermutation:
        """Convert to the bounded affine permutation."""
        return AffinePermutation.from_one_line(self.pi, self.coloops)

    @property
    def k(self) -> int:
        """Rank of the cell: the number of anti-excedances."""
        return len(self.anti_excedances())

    def anti_excedances(self) -> frozenset[int]:
        """The values ``pi(i) < i`` together with the coloops (the first necklace set)."""
        return frozenset(p for i, p in enumerate(self.pi, 1) if p < i) | self.coloops

    def weak_excedances(self) -> frozenset[int]:
        """Positions with ``pi(i) > i`` together with the loops."""
        return frozenset(i for i, p in enumerate(self.pi, 1) if p > i or (p == i and i not in self.coloops))

    def chords(self) -> list[tuple[int, int]]:
        """The pairs ``(i, pi(i))`` for non-fixed ``i``."""
        return [(i, p) for i, p in enumerate(self.pi, 1) if p != i]

    def crossings(self) -> int:
        """Number of unordered pairs of chords that cross as straight chords of a circle."""
        chords = self.chords()
        count = 0
        for a in range(len(chords)):
            for b in range(a + 1, len(chords)):
                (p, q), (r, s) = chords[a], chords[b]
                if len({p, q, r, s}) < 4:
                    continue
                lo, hi = min(p, q), max(p, q)
                if (lo < r < hi) != (lo < s < hi):
                    count += 1
        return count

    def cycle_type(self) -> tuple[int, ...]:
        """Sorted cycle lengths of the permutation."""
        return tuple(sorted((len(c) for c in cycles(self.pi)), reverse=True))

    def to_latex(self) -> str:
        """One-line notation with coloops underlined."""
        parts = [f"\\underline{{{p}}}" if i in self.coloops else str(p) for i, p in enumerate(self.pi, 1)]
        return "(" + ",\\,".join(parts) + ")"
