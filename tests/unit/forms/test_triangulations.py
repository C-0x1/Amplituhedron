import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.forms.triangulations import (
    bcfw_m4,
    fan,
    is_triangulation_of_cyclic,
    polygon_fan,
    triangulation_from_hull,
)
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.invariants import triangulation_size


def test_fans_and_bcfw():
    assert fan(6, 4, 1) == bcfw_m4(6) == [(1, 2, 3, 4, 5), (1, 2, 3, 5, 6), (1, 3, 4, 5, 6)]
    assert polygon_fan(5, 1) == [(1, 2, 3), (1, 3, 4), (1, 4, 5)] and polygon_fan(5, 3) == fan(5, 2, 3)
    for n in range(5, 10):
        assert len(bcfw_m4(n)) == triangulation_size(n, 1, 4) and sorted(bcfw_m4(n)) == sorted(fan(n, 4, 1))


@pytest.mark.parametrize("n,m", [(5, 2), (7, 2), (6, 3), (7, 4), (8, 4), (5, 1)])
def test_fans_are_triangulations(n, m):
    for ref in range(1, n + 1):
        assert is_triangulation_of_cyclic(fan(n, m, ref), n, m)
    assert not is_triangulation_of_cyclic(fan(n, m, 1)[:-1], n, m)


def test_non_triangulations_are_rejected():
    assert is_triangulation_of_cyclic([(1, 2, 3), (1, 3, 4)], 4, 2)
    assert is_triangulation_of_cyclic([(1, 2, 4), (2, 3, 4)], 4, 2)
    assert not is_triangulation_of_cyclic([(1, 2, 3), (1, 3, 4), (1, 2, 4)], 4, 2)
    assert not is_triangulation_of_cyclic([(1, 2, 3), (1, 2, 3)], 3, 2)
    assert not is_triangulation_of_cyclic([(1, 2, 3), (2, 3, 4)], 4, 2)
    assert not is_triangulation_of_cyclic([(1, 2, 2)], 3, 2)


def test_hull_triangulation():
    for n, m, ref in [(6, 2, 1), (6, 3, 2), (7, 4, 1), (5, 1, 3)]:
        Z = moment_curve_data(range(n), m + 1)
        assert triangulation_from_hull(Z, ref) == fan(n, m, ref)
    square = [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]
    assert triangulation_from_hull(square, 1) == [(1, 2, 3), (1, 3, 4)]
    with pytest.raises(ValidationError):
        triangulation_from_hull(square, 5)
    with pytest.raises(ValidationError):
        triangulation_from_hull([[-1, 0, 0], [1, 1, 0], [1, 0, 1]])
