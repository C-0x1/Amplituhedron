import numpy as np
import pytest

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.exact_linalg import matmul
from amplituhedron.tree.mapping import chart_coordinates
from amplituhedron.tree.projections import (
    Projection,
    apply,
    chart_points,
    coordinate_projection,
    pca_projection,
    plucker_embedding,
    random_orthogonal_projection,
)

Y = [[-5, -20, -70, -254], [10, 30, 100, 354]]


def test_pca_of_a_plane():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(60, 2)) @ rng.normal(size=(2, 5)) + 7.0
    p = pca_projection(points, 2)
    assert p.explained_variance == pytest.approx(1.0) and p.kind == "pca"
    assert pca_projection(points, 1).explained_variance < 1.0
    flat = apply(p, points)
    assert flat.shape == (60, 2) and np.allclose(flat.mean(axis=0), 0.0)
    gram = (points - points.mean(axis=0)) @ (points - points.mean(axis=0)).T
    assert np.allclose(flat @ flat.T, gram)
    assert pca_projection(np.ones((4, 3)), 2).explained_variance == 1.0


def test_every_projection_carries_the_disclaimer():
    projections = [
        coordinate_projection(6, (0, 3)),
        pca_projection(np.eye(6), 3),
        random_orthogonal_projection(6, 2, seed=1),
        Projection(np.zeros((1, 6)), "custom", 6, 1, disclaimer="ignored"),
    ]
    for p in projections:
        start = f"This is a {p.target_dim}-dimensional projection of a 6-dimensional object"
        assert p.disclaimer.startswith(start)
        assert p.disclaimer.endswith("it does not contain all information about it.")


def test_builders():
    c = coordinate_projection(4, (2, 0))
    assert np.array_equal(apply(c, [[1, 2, 3, 4]]), [[3.0, 1.0]]) and c.explained_variance is None
    r = random_orthogonal_projection(5, 3, seed=4)
    assert np.allclose(r.matrix @ r.matrix.T, np.eye(3))
    assert np.array_equal(r.matrix, random_orthogonal_projection(5, 3, seed=4).matrix)
    for bad in [(4, (0, 0)), (4, (0, 4)), (2, (0, 1, 1))]:
        with pytest.raises(ValidationError):
            coordinate_projection(*bad)
    with pytest.raises(ValidationError):
        random_orthogonal_projection(2, 3)
    with pytest.raises(DimensionError):
        apply(c, [[1, 2, 3]])
    with pytest.raises(DimensionError):
        Projection(np.zeros((2, 2)), "custom", 3, 2)


def test_plucker_embedding_is_a_function_of_the_plane():
    v = plucker_embedding(Y)
    assert v.shape == (6,) and np.linalg.norm(v) == pytest.approx(1.0)
    for G in ([[2, 1], [5, 7]], [[0, 1], [1, 0]], [[-3, 0], [1, 1]]):
        assert np.allclose(plucker_embedding(matmul(G, Y)), v)
    assert not np.allclose(plucker_embedding([[1, 0, 0, 0], [0, 1, 0, 0]]), v)
    with pytest.raises(ValidationError):
        plucker_embedding([[1, 2, 3], [2, 4, 6]])


def test_chart_points():
    pts = chart_points([Y, matmul([[1, 1], [0, 2]], Y)])
    assert pts.shape == (2, 4) and np.allclose(pts[0], pts[1])
    assert np.allclose(pts[0], np.array(chart_coordinates(Y), dtype=float).reshape(-1))
