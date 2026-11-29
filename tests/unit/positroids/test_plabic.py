import pytest

from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.plabic import PlabicGraph


@pytest.mark.parametrize("kn", [(1, 3), (2, 4), (2, 5), (3, 6)])
def test_trips_and_faces(kn):
    for f in enumerate_cells(*kn):
        G = PlabicGraph.from_affine(f)
        assert G.trip_permutation() == f.one_line() and G.affine() == f
        assert G.counts()["faces"] - 1 == f.dimension() and G.is_reduced()


def test_top_cells():
    G = PlabicGraph.from_affine((3, 4, 5, 6))
    assert G.counts() == {"internal_vertices": 4, "edges": 8, "faces": 5}
    assert all(len(G.rot[v]) == 3 for v in G.color)
    H = PlabicGraph.from_affine((4, 5, 6, 7, 8, 9))
    assert H.counts() == {"internal_vertices": 12, "edges": 21, "faces": 10}
    nxg = G.to_networkx()
    assert nxg.number_of_nodes() == 8 and nxg.number_of_edges() == 8
    K = G.copy()
    K.color[next(iter(K.color))] = "x"
    assert "x" not in G.color.values()
