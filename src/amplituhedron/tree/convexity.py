r"""Numerical convexity checks for the :math:`k = 1` amplituhedron and positivity diagnostics.

The hull computations here use floating-point routines of SciPy and carry the status *numeric*;
the exact counterparts are :func:`amplituhedron.tree.cyclic_polytope.contains_point` and the
sign-flip tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.types import Subset, to_exact, to_float
from amplituhedron.tree.cyclic_polytope import gale_facets
from amplituhedron.tree.membership import boundary_brackets, flip_sequence, in_interior
from amplituhedron.tree.sign_variation import sign_pattern, var, var_bar

__all__ = ["convex_hull_k1", "hull_matches_gale", "in_hull_lp", "positivity_diagnostics"]
__features__ = ("R23",)

_ASSUMPTIONS = {
    1: "m = 1: var = k describes the interior and var_bar = k the closed amplituhedron (theorem).",
    2: "m = 2: the closed sign-flip conditions describe the amplituhedron (theorem);"
    " the strict conditions describe an open subset.",
    4: "m = 4: images of totally positive matrices satisfy the conditions; sufficiency is a conjecture.",
}


def _vector(Y: Any) -> np.ndarray:
    nested = isinstance(Y[0], (list, tuple, np.ndarray))
    return np.asarray(to_float(Y if nested else [Y]), dtype=float).reshape(-1)


def _positive_functional(A: np.ndarray) -> np.ndarray:
    """A vector ``w`` with ``A w > 0``: the first coordinate if possible, else from a linear program."""
    n, d = A.shape
    if (A[:, 0] > 0).all():
        return np.eye(d)[0]
    from scipy.optimize import linprog

    rows = A / np.linalg.norm(A, axis=1, keepdims=True)
    res = linprog(
        [0.0] * d + [-1.0],
        A_ub=np.hstack([-rows, np.ones((n, 1))]),
        b_ub=np.zeros(n),
        bounds=[(-1, 1)] * d + [(None, 1)],
    )
    if res.status != 0 or res.x[-1] <= 1e-12:
        raise ValidationError("the rows of Z do not lie in an open half-space")
    return np.asarray(res.x[:d])


def _affine_chart(Z: Any) -> np.ndarray:
    """Coordinates of the rows of ``Z`` in an affine chart in which all of them are finite."""
    A = to_float(Z)
    w = _positive_functional(A)
    keep = [j for j in range(A.shape[1]) if j != int(np.argmax(np.abs(w)))]
    return np.asarray(A[:, keep] / (A @ w)[:, None])


def convex_hull_k1(Z: Any) -> dict[str, Any]:
    """Convex hull of the rows of ``Z`` in an affine chart (numeric).

    The chart is ``y = Z[:, 1:] / Z[:, 0]`` when the first column is positive; otherwise a
    positive linear functional is found by linear programming and used as the denominator.
    Returns the labels of the vertices and the facets as sorted label tuples.
    """
    y = _affine_chart(Z)
    if y.shape[1] == 1:
        lo, hi = int(np.argmin(y[:, 0])) + 1, int(np.argmax(y[:, 0])) + 1
        return {"vertices": sorted({lo, hi}), "facets": sorted({(lo,), (hi,)})}
    from scipy.spatial import ConvexHull

    hull = ConvexHull(y)
    facets: set[Subset] = {tuple(sorted(int(v) + 1 for v in simplex)) for simplex in hull.simplices}
    return {"vertices": sorted(int(v) + 1 for v in hull.vertices), "facets": sorted(facets)}


def hull_matches_gale(Z: Any) -> bool:
    """Return ``True`` when the numerically computed facets are the facets given by Gale evenness."""
    B = to_exact(Z)
    n, m = len(B), len(B[0]) - 1
    hull = convex_hull_k1(B)
    expected = sorted(gale_facets(n, m))
    return hull["facets"] == expected and hull["vertices"] == sorted({v for F in expected for v in F})


def in_hull_lp(Y: Any, Z: Any, projective: bool = True) -> bool:
    """Feasibility of ``c >= 0``, ``c Z = Y`` by linear programming (numeric).

    With ``projective=True`` the point ``-Y`` is tried as well, since ``Y`` and ``-Y`` are the same
    point of projective space.  This tests the closed cone, so points on the boundary count as
    inside up to the tolerance of the solver.
    """
    from scipy.optimize import linprog

    A = to_float(Z)
    y = _vector(Y)
    if y.shape[0] != A.shape[1]:
        raise DimensionError(f"Y must have {A.shape[1]} entries, got {y.shape[0]}")
    scale = np.abs(A).max(axis=0)
    scale[scale == 0] = 1.0
    A_eq = (A / scale).T
    for sign in (1.0, -1.0) if projective else (1.0,):
        b = sign * y / scale
        norm = np.abs(b).max()
        res = linprog(np.zeros(A.shape[0]), A_eq=A_eq, b_eq=b / (norm if norm > 0 else 1.0), bounds=(0, None))
        if res.status == 0:
            return True
    return False


def positivity_diagnostics(Y: Any, Z: Any, m: int) -> dict[str, Any]:
    """Everything the sign-flip test looks at, with the statement of what the test means for this ``m``."""
    flips = flip_sequence(Y, Z, m)
    edges = boundary_brackets(Y, Z, m)
    return {
        "inside": in_interior(Y, Z, m),
        "k": len(to_exact(Y)),
        "boundary_brackets": edges,
        "boundary_signs": sign_pattern(list(edges.values())),
        "flip_sequence": flips,
        "flip_signs": sign_pattern(flips),
        "var": var(flips),
        "var_bar": var_bar(flips),
        "assumptions": _ASSUMPTIONS[m],
    }
