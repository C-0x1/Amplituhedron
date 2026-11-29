r"""Momentum-conserving kinematics from spinors and from Hodges' formula.

Given rows :math:`Z_i = (\lambda_i^1, \lambda_i^2, \mu_i^1, \mu_i^2)` with non-vanishing
adjacent brackets, the spinors

.. math::

   \tilde\lambda_i = \frac{\langle i{-}1\, i \rangle \mu_{i+1} + \langle i{+}1\, i{-}1 \rangle \mu_i
                           + \langle i\, i{+}1 \rangle \mu_{i-1}}
                          {\langle i{-}1\, i \rangle \langle i\, i{+}1 \rangle}

(cyclic labels) satisfy momentum conservation identically.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.rng import make_rng
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_exact, to_fraction
from amplituhedron.physics.spinors import add, angle, dot, momentum, square

__all__ = [
    "Kinematics",
    "four_point_example",
    "hodges_lambda_tilde",
    "random_kinematics",
    "validate_kinematics",
]
__features__ = ("R30",)

Spinors = tuple[tuple[Fraction, Fraction], ...]


def _spinors(rows: Iterable[Sequence[Any]]) -> Spinors:
    out = tuple((to_fraction(r[0]), to_fraction(r[1])) for r in rows)
    return out


@dataclass(frozen=True)
class Kinematics:
    """Spinor-helicity data of ``n`` massless particles (1-based labels).

    Parameters
    ----------
    lam, lamt
        The spinors, one pair of numbers per particle.

    Examples
    --------
    >>> kin = four_point_example()
    >>> kin.n, kin.conserves_momentum(), kin.mandelstam(1, 2) == kin.mandelstam(3, 4)
    (4, True, True)
    """

    lam: Spinors
    lamt: Spinors

    def __post_init__(self) -> None:
        object.__setattr__(self, "lam", _spinors(self.lam))
        object.__setattr__(self, "lamt", _spinors(self.lamt))
        if len(self.lam) != len(self.lamt) or len(self.lam) < 3:
            raise ValidationError("lam and lamt must list the same number (at least three) of particles")

    @property
    def n(self) -> int:
        """Number of particles."""
        return len(self.lam)

    def angle(self, i: int, j: int) -> Fraction:
        """The bracket ``<i j>``."""
        return angle(self.lam, i, j)

    def square(self, i: int, j: int) -> Fraction:
        """The bracket ``[i j]``."""
        return square(self.lamt, i, j)

    def momentum(self, i: int) -> list[list[Fraction]]:
        """The bispinor of particle ``i``."""
        return momentum(self.lam, self.lamt, i)

    def total_momentum(self) -> list[list[Fraction]]:
        """Sum of all momenta."""
        return add(*(self.momentum(i) for i in range(1, self.n + 1)))

    def is_on_shell(self) -> bool:
        """Always ``True``: every momentum is a product of two spinors."""
        return all(det(self.momentum(i)) == 0 for i in range(1, self.n + 1))

    def conserves_momentum(self) -> bool:
        """Return ``True`` when the momenta sum to zero exactly."""
        return all(x == 0 for row in self.total_momentum() for x in row)

    def mandelstam(self, *labels: int) -> Fraction:
        """The invariant ``(p_a + p_b + ...)^2`` of the given particles."""
        total = add(*(self.momentum(i) for i in labels))
        return to_fraction(dot(total, total))

    def gram_determinant(self, labels: Sequence[int]) -> Fraction:
        """Determinant of the matrix of products ``p_a . p_b`` of the given momenta.

        Bispinors are four-dimensional, so the determinant vanishes identically for five or
        more momenta.
        """
        ps = [self.momentum(i) for i in labels]
        return det([[dot(p, q) for q in ps] for p in ps])


def hodges_lambda_tilde(Z: Any) -> list[list[Fraction]]:
    """The spinors ``lamt_i`` given by Hodges' formula for rows ``(lam1, lam2, mu1, mu2)``.

    References
    ----------
    [Hodges2013]

    Raises
    ------
    DegeneracyError
        If an adjacent bracket ``<i i+1>`` vanishes.
    """
    rows = to_exact(Z)
    n = len(rows)
    if n < 3 or len(rows[0]) != 4:
        raise ValidationError("momentum twistors form an n x 4 matrix with n >= 3")
    lam = [row[:2] for row in rows]
    out = []
    for i in range(1, n + 1):
        p, q = (i - 2) % n + 1, i % n + 1
        a, b, c = angle(lam, p, i), angle(lam, q, p), angle(lam, i, q)
        if a == 0 or c == 0:
            raise DegeneracyError(f"an adjacent angle bracket at particle {i} vanishes")
        out.append(
            [
                (a * rows[q - 1][2 + t] + b * rows[i - 1][2 + t] + c * rows[p - 1][2 + t]) / (a * c)
                for t in range(2)
            ]
        )
    return out


def random_kinematics(n: int, seed: int | None = None) -> Kinematics:
    """Reproducible random rational kinematics with exact momentum conservation."""
    if n < 4:
        raise ValidationError(f"need n >= 4, got {n}")
    rng = make_rng(seed)
    while True:
        Z = [
            [Fraction(int(rng.integers(-9, 10)), int(rng.integers(1, 4))) for _ in range(4)] for _ in range(n)
        ]
        lam = [row[:2] for row in Z]
        if all(angle(lam, i, j) != 0 for i in range(1, n + 1) for j in range(i + 1, n + 1)):
            kin = Kinematics(_spinors(lam), _spinors(hodges_lambda_tilde(Z)))
            if validate_kinematics(kin).value["valid"]:
                return kin


def four_point_example() -> Kinematics:
    """A fixed four-point configuration with small rational entries."""
    Z = [[1, 0, 1, 2], [1, 1, 0, 1], [1, 2, 3, 0], [1, 3, 1, 5]]
    return Kinematics(_spinors(row[:2] for row in Z), _spinors(hodges_lambda_tilde(Z)))


def validate_kinematics(kin: Kinematics) -> Result[dict[str, Any]]:
    """Check momentum conservation and genericity, listing every violated condition (exact).

    The conditions are: the momenta sum to zero; no ``<i i+1>`` or ``[i i+1]`` vanishes; and no
    planar invariant ``(p_i + ... + p_j)^2`` vanishes.  Four-dimensionality needs no check: it is
    built into the spinor variables.
    """
    n = kin.n
    violations: list[str] = []
    if not kin.conserves_momentum():
        violations.append("momentum is not conserved")
    for i in range(1, n + 1):
        j = i % n + 1
        if kin.angle(i, j) == 0:
            violations.append(f"<{i} {j}> vanishes")
        if kin.square(i, j) == 0:
            violations.append(f"[{i} {j}] vanishes")
    for size in range(2, n - 1):
        for start in range(1, n + 1):
            labels = [(start + t - 1) % n + 1 for t in range(size)]
            if 2 * size > n or (2 * size == n and start > n // 2):
                continue
            if kin.mandelstam(*labels) == 0:
                violations.append(f"the planar invariant of {tuple(labels)} vanishes")
    report = {"valid": not violations, "violations": violations, "n": n}
    return Result(report, Provenance(Status.EXACT, "exact rational arithmetic"))
