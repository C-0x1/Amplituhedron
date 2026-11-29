import pytest
import sympy

from amplituhedron.core.errors import DegeneracyError, DimensionError, PositivityError
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.mapping import (
    amplituhedron_map,
    chart_coordinates,
    chart_of,
    image_point,
    map_many,
    map_symbolic,
    same_image,
)

Z = moment_curve_data([0, 1, 2, 3, 4], 4)
C2 = [[1, 0, -1, -2, -3], [0, 1, 2, 3, 4]]
Y = [[-5, -20, -70, -254], [10, 30, 100, 354]]


def test_reference_point():
    assert amplituhedron_map(C2, Z) == Y
    with pytest.raises(DimensionError):
        amplituhedron_map(C2, Z[:4])


def test_image_point_status():
    result = image_point(C2, Z)
    assert result.value == Y and result.status is Status.THEOREM
    assert result.provenance.references == ("ArkaniHamedTrnka2014",)
    assert image_point(C2, Z, check=False).status is Status.EXACT
    with pytest.raises(PositivityError):
        image_point([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0]], Z)
    with pytest.raises(PositivityError):
        image_point([[1, 1, 1, 1, 1], [2, 2, 2, 2, 2]], Z)
    with pytest.raises(PositivityError):
        image_point(C2, [Z[1], Z[0], *Z[2:]])


def test_chart():
    rep = chart_of(Y)
    assert [row[:2] for row in rep] == [[1, 0], [0, 1]] and same_image(Y, rep)
    y = chart_coordinates(Y)
    assert (len(y), len(y[0])) == (2, 2) and y == [row[2:] for row in rep]
    assert not same_image(Y, [[1, 0, 0, 0], [0, 1, 0, 0]])
    with pytest.raises(DegeneracyError):
        chart_of([[0, 0, 1, 0], [0, 0, 0, 1]])


def test_symbolic_and_many():
    exact = map_symbolic(C2, Z)
    assert exact == sympy.Matrix(Y)
    a = sympy.Symbol("a")
    sym = map_symbolic(sympy.Matrix([[1, a, 0, 0, 0]]), [row[:2] for row in Z])
    assert sym == sympy.Matrix([[1 + a, a]])
    samples = sample_many(2, 5, 3, seed=5)
    images = map_many(samples, Z)
    assert images == [amplituhedron_map(s.matrix, Z) for s in samples]
    assert images == map_many([s.matrix for s in samples], Z)
