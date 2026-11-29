r"""Soft, collinear and factorisation limits of tree amplitudes.

Soft limits are taken along momentum-conserving families built from momentum twistors: the
twistor :math:`Z_s` is replaced by :math:`Z_{s-1} + Z_{s+1} + t Z_s`, which sends
:math:`p_s \to 0` linearly in :math:`t` while keeping every other :math:`\lambda_i` fixed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_fraction
from amplituhedron.physics.berends_giele import standard_amplitude
from amplituhedron.physics.kinematics import Kinematics, random_kinematics
from amplituhedron.physics.momentum_twistors import kinematics_from_twistors, random_twistors
from amplituhedron.physics.parke_taylor import mhv_amplitude
from amplituhedron.physics.spinors import add

__all__ = [
    "collinear_limit_check",
    "collinear_splitting",
    "factorization_residue",
    "pole_family",
    "soft_factor",
    "soft_limit_check",
]

Family = Callable[[Any], Kinematics]


def soft_factor(kin: Kinematics, s: int, h: int = 1) -> Fraction:
    r"""Leading soft factor of gluon ``s`` between its neighbours ``a = s - 1`` and ``b = s + 1``.

    :math:`\langle a b \rangle / (\langle a s \rangle \langle s b \rangle)` for positive helicity
    and :math:`-[a b] / ([a s] [s b])` for negative helicity.
    """
    n = kin.n
    a, b = (s - 2) % n + 1, s % n + 1
    if h > 0:
        num, den = kin.angle(a, b), kin.angle(a, s) * kin.angle(s, b)
    else:
        num, den = -kin.square(a, b), kin.square(a, s) * kin.square(s, b)
    if den == 0:
        raise DegeneracyError("a bracket with the soft particle vanishes")
    return num / den


def soft_limit_check(
    n: int,
    seed: int = 0,
    scales: Sequence[Any] = (Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)),
    s: int | None = None,
    helicities: Sequence[int] | None = None,
) -> Result[dict[str, Any]]:
    """Compare ``A_n`` with ``soft_factor * A_(n-1)`` as particle ``s`` becomes soft.

    With ``helicities=None`` the MHV amplitudes with negative helicities 1 and 2 are used; the
    soft factor is then exact for every ``t``.  Otherwise both amplitudes are computed with the
    Berends–Giele recursion and the ratio tends to one.  The ratios are exact numbers; that
    they converge is numeric evidence.
    """
    soft = n if s is None else s
    if n < 5 or not 1 <= soft <= n:
        raise ValidationError("need n >= 5 and a soft particle in 1..n")
    hel = None if helicities is None else tuple(helicities)
    if hel is None and soft in (1, 2):
        raise ValidationError("the default MHV check keeps particles 1 and 2; choose another soft particle")
    Z = random_twistors(n, seed)
    lower_kin = kinematics_from_twistors([row for i, row in enumerate(Z, start=1) if i != soft])
    if hel is None:
        lower = mhv_amplitude(lower_kin, 1, 2)
    else:
        lower = standard_amplitude(lower_kin, [h for i, h in enumerate(hel, start=1) if i != soft])
    before, after = Z[(soft - 2) % n], Z[soft % n]
    ratios = []
    for t in scales:
        tt = to_fraction(t)
        moved = [list(row) for row in Z]
        moved[soft - 1] = [x + y + tt * z for x, y, z in zip(before, after, Z[soft - 1])]
        kin = kinematics_from_twistors(moved)
        upper = mhv_amplitude(kin, 1, 2) if hel is None else standard_amplitude(kin, hel)
        ratios.append(upper / (soft_factor(kin, soft, 1 if hel is None else hel[soft - 1]) * lower))
    errors = [abs(r - 1) for r in ratios]
    report = {
        "scales": [to_fraction(t) for t in scales],
        "ratios": ratios,
        "errors": errors,
        "converges": all(e2 <= e1 for e1, e2 in zip(errors, errors[1:])),
    }
    return Result(report, Provenance(Status.NUMERIC, "exact ratios along a soft family"))


def collinear_splitting(z: float, hel: Sequence[int]) -> float:
    r"""Coefficient ``c`` of the holomorphic splitting amplitude :math:`c / \langle a b \rangle`.

    ``hel = (h_P, h_a, h_b)`` lists the helicity of the merged leg as it appears in the
    amplitude with one particle fewer, followed by the helicities of the collinear pair with
    momentum fractions ``z`` and ``1 - z``:

    * ``(+, +, +)``: :math:`1 / \sqrt{z (1 - z)}`
    * ``(-, -, +)``: :math:`z^2 / \sqrt{z (1 - z)}`
    * ``(-, +, -)``: :math:`(1 - z)^2 / \sqrt{z (1 - z)}`

    These are the cases that occur in MHV amplitudes; the others involve square brackets and
    are not provided.

    References
    ----------
    [Dixon1996]
    """
    if not 0 < z < 1:
        raise ValidationError("the momentum fraction must lie strictly between 0 and 1")
    root = math.sqrt(z * (1 - z))
    table = {(1, 1, 1): 1.0, (-1, -1, 1): z**2, (-1, 1, -1): (1 - z) ** 2}
    key = tuple(1 if h > 0 else -1 for h in hel)
    if key not in table:
        raise ValidationError(f"no holomorphic splitting amplitude for helicities {key}")
    return table[key] / root


def collinear_limit_check(
    n: int,
    seed: int = 0,
    z: float = 0.3,
    scales: Sequence[float] = (1e-2, 1e-3, 1e-4),
    minus: tuple[int, int] = (1, 2),
    pair: tuple[int, int] | None = None,
) -> Result[dict[str, Any]]:
    r"""Check the collinear limit of an MHV amplitude in floating point (numeric).

    Particles ``pair = (a, a + 1)`` of the ``n``-point amplitude are made collinear,
    :math:`\lambda_a = \sqrt{z} \lambda_P` and
    :math:`\lambda_{a+1} = \sqrt{1 - z} \lambda_P + \epsilon\, \eta`, and
    :math:`A_n \langle a\, a{+}1 \rangle` is compared with the splitting coefficient times
    :math:`A_{n-1}`.  MHV amplitudes depend only on the :math:`\lambda_i`, so no
    :math:`\tilde\lambda_i` are needed.
    """
    a, b = (n - 1, n) if pair is None else pair
    if b != a + 1 or not 1 <= a < n or n < 5 or len(set(minus)) != 2:
        raise ValidationError("the collinear pair must be adjacent, with n >= 5 and two negative helicities")
    lower = [[float(x) for x in spinor] for spinor in random_kinematics(n - 1, seed).lam]
    eta = make_rng(seed).normal(size=2)

    def pt(spinors: list[list[float]], i: int, j: int) -> float:
        lam = np.array(spinors)
        br = lambda p, q: lam[p - 1, 0] * lam[q - 1, 1] - lam[p - 1, 1] * lam[q - 1, 0]  # noqa: E731
        den = np.prod([br(p, p % len(lam) + 1) for p in range(1, len(lam) + 1)])
        return float(br(i, j) ** 4 / den)

    def merged(label: int) -> int:
        return label if label <= a else label - 1

    h_a, h_b = (-1 if a in minus else 1), (-1 if b in minus else 1)
    coefficient = collinear_splitting(z, (-1 if -1 in (h_a, h_b) else 1, h_a, h_b))
    reduced = pt(lower, merged(minus[0]), merged(minus[1]))
    ratios = []
    for eps in scales:
        spinors = [list(s) for s in lower[: a - 1]]
        parent = lower[a - 1]
        spinors.append([math.sqrt(z) * x for x in parent])
        spinors.append([math.sqrt(1 - z) * x + eps * float(e) for x, e in zip(parent, eta)])
        spinors.extend(list(s) for s in lower[a:])
        lam = np.array(spinors)
        ab = lam[a - 1, 0] * lam[b - 1, 1] - lam[a - 1, 1] * lam[b - 1, 0]
        ratios.append(pt(spinors, *minus) * float(ab) / (coefficient * reduced))
    report = {"scales": list(scales), "ratios": ratios, "errors": [abs(r - 1) for r in ratios]}
    return Result(report, Provenance(Status.NUMERIC, "floating-point evaluation of Parke-Taylor formulas"))


def pole_family(n: int, channel: Sequence[int], seed: int = 0) -> Family:
    """A momentum-conserving family on which the invariant of consecutive particles vanishes linearly.

    For ``channel = (i, ..., j)`` the twistor ``Z_(j+1)`` is replaced by
    ``Z_(i-1) + Z_i + Z_j + t Z_(j+1)``.
    """
    labels = tuple(channel)
    if not 3 <= len(labels) <= n - 3 or any(b != a % n + 1 for a, b in zip(labels, labels[1:])):
        raise ValidationError("the channel must consist of 3 to n - 3 cyclically consecutive particles")
    Z = random_twistors(n, seed)
    i, j = labels[0], labels[-1]
    rows = [Z[(i - 2) % n], Z[i - 1], Z[j - 1]]
    target = j % n

    def family(t: Any) -> Kinematics:
        tt = to_fraction(t)
        moved = [list(row) for row in Z]
        moved[target] = [sum(r[q] for r in rows) + tt * Z[target][q] for q in range(4)]
        return kinematics_from_twistors(moved)

    return family


def factorization_residue(
    kin_family: Family,
    channel: Sequence[int],
    helicities: Sequence[int],
    ts: Sequence[Any] = (Fraction(1, 100), Fraction(1, 1000), Fraction(1, 10000)),
) -> Result[dict[str, Any]]:
    r"""Measure multi-particle factorisation on a pole (experimental).

    For each ``t`` the function evaluates :math:`s\, A_n` and
    :math:`\sum_h A_L(\text{channel}, (-P)^{h})\, A_R(P^{-h}, \text{rest})` with the Berends–Giele
    recursion and reports their ratio.  The momentum :math:`P` of the channel is nearly null
    and is written as :math:`\lambda_P \tilde\lambda_P` with the help of reference spinors; the
    leg :math:`-P` uses :math:`(\lambda_P, -\tilde\lambda_P)`.  With these conventions the measured
    ratio tends to :math:`-1`.  The construction is experimental: the sub-amplitudes are evaluated
    slightly off shell, and the limit is inferred from finitely many values of ``t``.
    """
    labels, hel = tuple(channel), tuple(helicities)
    eta, etat = (Fraction(2), Fraction(1)), (Fraction(1), Fraction(3))
    ratios = []
    for t in ts:
        kin = kin_family(t)
        n = kin.n
        P = add(*(kin.momentum(i) for i in labels))
        lam_p = tuple(P[a][0] * etat[1] - P[a][1] * etat[0] for a in range(2))
        row = [eta[0] * P[1][b] - eta[1] * P[0][b] for b in range(2)]
        norm = lam_p[0] * row[0] / P[0][0]
        lamt_p = tuple(x / norm for x in row)
        rest = [(labels[-1] + q - 1) % n + 1 for q in range(1, n - len(labels) + 1)]
        total = Fraction(0)
        for h in (1, -1):
            left = Kinematics(
                (*(kin.lam[i - 1] for i in labels), lam_p),
                (*(kin.lamt[i - 1] for i in labels), tuple(-x for x in lamt_p)),
            )
            right = Kinematics(
                (lam_p, *(kin.lam[i - 1] for i in rest)), (lamt_p, *(kin.lamt[i - 1] for i in rest))
            )
            a_left = standard_amplitude(left, (*(hel[i - 1] for i in labels), h))
            total += a_left * standard_amplitude(right, (-h, *(hel[i - 1] for i in rest)))
        if total == 0:  # pragma: no cover - needs exactly vanishing sub-amplitudes
            raise DegeneracyError("the product of sub-amplitudes vanishes for these helicities")
        ratios.append(kin.mandelstam(*labels) * standard_amplitude(kin, hel) / total)
    report = {
        "ts": [to_fraction(t) for t in ts],
        "ratios": ratios,
        "errors": [abs(float(r) + 1.0) for r in ratios],
        "expected_limit": -1,
    }
    provenance = Provenance(
        Status.EXPERIMENTAL,
        "Berends-Giele amplitudes near a multi-particle pole",
        assumptions=(
            "sub-amplitudes are evaluated slightly off shell",
            "limit inferred from finitely many t",
        ),
    )
    return Result(report, provenance)
