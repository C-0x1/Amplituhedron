import pytest

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.grassmannian.coordinates import (
    available_charts,
    chart_coordinates,
    from_chart,
    schubert_cell,
    schubert_dimension,
    to_chart,
    transition,
)
from amplituhedron.grassmannian.matrices import same_point

C = [[1, 0, -1, -2], [0, 1, 3, 4]]


def test_charts():
    assert to_chart(C, (1, 2)) == C
    assert chart_coordinates(C, (1, 2)) == [[-1, -2], [3, 4]]
    for I in available_charts(C):
        assert same_point(from_chart(chart_coordinates(C, I), I, 4), C)
    A = chart_coordinates(C, (1, 2))
    assert transition(transition(A, (1, 2), (2, 4), 4), (2, 4), (1, 2), 4) == A


def test_missing_chart_and_schubert():
    B = [[1, 1, 0, 0], [0, 0, 1, 1]]
    with pytest.raises(DegeneracyError):
        to_chart(B, (1, 2))
    assert schubert_cell(B) == (1, 3)
    assert (schubert_dimension((1, 2), 4), schubert_dimension((3, 4), 4), schubert_dimension((1, 3), 4)) == (
        4,
        0,
        3,
    )
