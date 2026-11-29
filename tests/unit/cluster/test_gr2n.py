import networkx as nx
import pytest

from amplituhedron.cluster.gr2n import (
    associahedron_graph,
    diagonals_cross,
    flip,
    flip_is_plucker_relation,
    triangulation_seed,
    triangulations,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.grassmannian.minors import minor
from amplituhedron.grassmannian.sampling import sample_positive


def test_catalan_numbers():
    assert [len(triangulations(n)) for n in (3, 4, 5, 6, 7)] == [1, 2, 5, 14, 42]
    assert all(len(T) == 3 for T in triangulations(6))
    assert all(not diagonals_cross(a, b) for T in triangulations(7) for a in T for b in T)
    with pytest.raises(ValidationError):
        triangulations(2)


def test_crossing():
    assert (
        diagonals_cross((1, 3), (2, 4))
        and diagonals_cross((2, 5), (1, 4))
        and not diagonals_cross((1, 3), (3, 5))
    )
    assert not diagonals_cross((1, 4), (2, 3)) and not diagonals_cross((1, 3), (1, 4))


def test_flips():
    T = frozenset({(1, 3), (1, 4), (1, 5)})
    assert flip(T, (1, 3)) == frozenset({(2, 4), (1, 4), (1, 5)}) and flip(flip(T, (1, 4)), (3, 5)) == T
    assert flip(frozenset({(1, 3)}), (1, 3)) == frozenset({(2, 4)})
    with pytest.raises(ValidationError):
        flip(T, (2, 4))


def test_associahedron():
    G = associahedron_graph(6)
    assert G.number_of_nodes() == 14 and G.number_of_edges() == 21 and nx.is_connected(G)
    assert all(degree == 3 for _node, degree in G.degree())
    assert associahedron_graph(5).number_of_edges() == 5


def test_flips_are_plucker_relations():
    C = sample_positive(2, 6, seed=4).matrix
    for T in triangulations(6):
        assert all(flip_is_plucker_relation(T, d, C) for d in T)
    seed = triangulation_seed(triangulations(6)[0], C)
    assert len(seed) == 9 and all(value == minor(C, d) > 0 for d, value in seed.items())
