import numpy as np
import pytest

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.tree.brackets import bracket, z_bracket
from amplituhedron.tree.convexity import convex_hull_k1, hull_matches_gale, in_hull_lp, positivity_diagnostics
from amplituhedron.tree.cyclic_polytope import gale_facets
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.membership import in_interior


@pytest.mark.parametrize("n,m", [(5, 1), (6, 2), (6, 3), (7, 4)])
def test_hull_matches_gale(n, m):
    assert hull_matches_gale(moment_curve_data(range(n), m + 1))
    assert hull_matches_gale(random_positive_data(n, m + 1, seed=n * m))


def test_hull_details():
    hull = convex_hull_k1(moment_curve_data(range(5), 3))
    assert hull["vertices"] == [1, 2, 3, 4, 5] and (1, 5) in hull["facets"] and len(hull["facets"]) == 5
    assert not hull_matches_gale([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1], [3, 1, 1]])
    with pytest.raises(ValidationError):
        convex_hull_k1([[1, 0], [-1, 0], [0, 1], [0, -1]])


def test_lp_agrees_with_sign_flips():
    Z = moment_curve_data(range(1, 8), 5)
    rng = np.random.default_rng(21)
    inside = on_boundary = 0
    facets = gale_facets(7, 4)
    for _ in range(100):
        c = [int(rng.integers(-1, 6)) for _ in range(7)]
        y = [sum(ci * row[j] for ci, row in zip(c, Z)) for j in range(5)]
        if not any(y):
            continue
        values = [
            bracket([y], Z, F) * z_bracket(Z, (next(v for v in range(1, 8) if v not in F), *F))
            for F in facets
        ]
        closed = all(v >= 0 for v in values) or all(v <= 0 for v in values)
        interior = closed and all(v != 0 for v in values)
        assert in_interior([y], Z, 4) == interior
        assert in_hull_lp(y, Z) == in_hull_lp([[-v for v in y]], Z) == closed
        inside += interior
        on_boundary += closed and not interior
    assert 10 < inside < 90 and on_boundary >= 1
    y = [sum(row[j] for row in Z) for j in range(5)]
    assert in_hull_lp(y, Z, projective=False) and not in_hull_lp([-v for v in y], Z, projective=False)
    with pytest.raises(DimensionError):
        in_hull_lp([1, 2, 3], Z)


def test_diagnostics():
    Z = moment_curve_data([0, 1, 2, 3, 4], 4)
    out = positivity_diagnostics([[-5, -20, -70, -254], [10, 30, 100, 354]], Z, 2)
    assert out["inside"] and out["var"] == 2 and out["boundary_signs"] == "+++++" and out["k"] == 2
    assert out["flip_signs"].count("+") + out["flip_signs"].count("-") == 4
    assert "theorem" in out["assumptions"]
    m4 = positivity_diagnostics([[2, 5, 15, 50, 180]], moment_curve_data(range(1, 7), 5), 4)
    assert "conjecture" in m4["assumptions"]
