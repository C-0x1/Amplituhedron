"""The parameters ``(n, k, m)`` of an amplituhedron and quantities derived from them."""

from __future__ import annotations

import math
from dataclasses import dataclass

from amplituhedron.core.errors import ValidationError

__all__ = ["AmplituhedronParams"]


@dataclass(frozen=True)
class AmplituhedronParams:
    r"""Parameters of the amplituhedron :math:`\mathcal{A}_{n,k,m}`.

    Parameters
    ----------
    n
        Number of external points (columns of :math:`C`, rows of :math:`Z`).
    k
        Dimension of the planes: :math:`C \in \mathrm{Gr}_{\ge 0}(k, n)`.
    m
        The amplituhedron lives in :math:`\mathrm{Gr}(k, k+m)`; ``m = 4`` is the physical case.
    loops
        Loop order (``0`` for the tree amplituhedron).

    Examples
    --------
    >>> p = AmplituhedronParams(6, 2, 4)
    >>> p.dimension, p.is_full, p.label
    (8, True, 'A(n=6,k=2,m=4)')
    """

    n: int
    k: int
    m: int = 4
    loops: int = 0

    def __post_init__(self) -> None:
        for name in ("n", "k", "m", "loops"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValidationError(f"{name} must be an integer, got {value!r}")
        if self.k < 0 or self.m < 1 or self.loops < 0:
            raise ValidationError("need k >= 0, m >= 1 and loops >= 0")
        if self.n < self.k + self.m:
            raise ValidationError(f"need n >= k + m, got n={self.n}, k={self.k}, m={self.m}")

    @property
    def grassmannian_dim(self) -> int:
        """Dimension :math:`k(n-k)` of the Grassmannian of :math:`C`."""
        return self.k * (self.n - self.k)

    @property
    def ambient_dim(self) -> int:
        """The number :math:`k+m` of columns of :math:`Z` and :math:`Y`."""
        return self.k + self.m

    @property
    def dimension(self) -> int:
        """Dimension :math:`km` of the amplituhedron."""
        return self.k * self.m

    @property
    def is_polytope(self) -> bool:
        """``True`` for ``k = 1``, where the amplituhedron is a cyclic polytope."""
        return self.k == 1

    @property
    def is_full(self) -> bool:
        """``True`` for ``n = k + m``, where the amplituhedron is the non-negative Grassmannian."""
        return self.n == self.k + self.m

    @property
    def num_plucker(self) -> int:
        """Number of Pluecker coordinates of :math:`C`."""
        return math.comb(self.n, self.k)

    @property
    def label(self) -> str:
        """Short text label."""
        return f"A(n={self.n},k={self.k},m={self.m})"

    def parity_dual(self) -> AmplituhedronParams:
        """Parameters ``(n, n-k-m, m)`` related by parity duality (even ``m`` only)."""
        if self.m % 2:
            raise ValidationError("parity duality is defined for even m")
        return AmplituhedronParams(self.n, self.n - self.k - self.m, self.m, self.loops)
