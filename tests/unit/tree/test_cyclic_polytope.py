import numpy as np
import pytest

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.tree.cyclic_polytope import (
    contains_point,
    f_vector,
    faces,
    fan_triangulation,
    gale_facets,
    is_neighborly,
    num_facets,
)
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.membership import in_interior


def test_gale_facets():
    assert gale_facets(6, 2) == [(1, 2), (1, 6), (2, 3), (3, 4), (4, 5), (5, 6)]
    assert gale_facets(4, 1) == [(1,), (4,)]
    assert [num_facets(n, 4) for n in (6, 7, 8)] == [9, 14, 20]
    assert [num_facets(n, 3) for n in (4, 5, 6)] == [4, 6, 8]
    with pytest.raises(ValidationError):
        gale_facets(4, 4)


def test_f_vectors():
    assert f_vector(6, 4) == [6, 15, 18, 9] and sum((-1) ** d * f for d, f in enumerate(f_vector(6, 4))) == 0
    assert f_vector(5, 2) == [5, 5] and f_vector(6, 3) == [6, 12, 8]
    assert faces(6, 4, 3) == gale_facets(6, 4) and len(faces(7, 4, 1)) == 21
    assert is_neighborly(7, 4) and is_neighborly(8, 5) and is_neighborly(5, 1)
    with pytest.raises(ValidationError):
        faces(6, 4, 4)


def test_contains_point_matches_sign_flips():
    Z = moment_curve_data(range(6), 3)
    rng = np.random.default_rng(5)
    inside = 0
    for _ in range(200):
        w = int(rng.integers(1, 4))
        y = [w, int(rng.integers(-1, 5 * w + 2)), int(rng.integers(-1, 25 * w + 2))]
        expected = in_interior([y], Z, 2)
        assert contains_point(y, Z) == contains_point([[-v for v in y]], Z) == expected
        inside += expected
    assert 10 < inside < 190
    assert not contains_point(Z[0], Z) and not contains_point([1, 1, 1], Z)
    with pytest.raises(DimensionError):
        contains_point([1, 2], Z)


def test_contains_point_in_dimension_four():
    Z = moment_curve_data(range(1, 8), 5)
    rng = np.random.default_rng(9)
    for _ in range(40):
        c = [int(rng.integers(-1, 5)) for _ in range(7)]
        y = [sum(ci * row[j] for ci, row in zip(c, Z)) for j in range(5)]
        if any(y):
            assert contains_point(y, Z) == in_interior([y], Z, 4)


def test_fan_triangulation():
    fan = fan_triangulation(6, 4, 1)
    assert len(fan) == 3 and all(S[0] == 1 and len(S) == 5 for S in fan)
    assert fan_triangulation(6, 2, 3) == [(1, 2, 3), (1, 3, 6), (3, 4, 5), (3, 5, 6)]
    with pytest.raises(ValidationError):
        fan_triangulation(6, 4, 7)
