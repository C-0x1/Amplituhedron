import pytest

from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.positroids.plabic_faces import face_label_cluster
from amplituhedron.positroids.plabic_moves import check_move_invariance, move_orbit, square_faces, square_move


def test_square_move_on_top_cell():
    f = (3, 4, 5, 6)
    G = PlabicGraph.from_affine(f)
    squares = square_faces(G)
    assert len(squares) == 1
    H = square_move(G, squares[0])
    assert face_label_cluster(H, f) == [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4)]
    assert H.trip_permutation() == G.trip_permutation() and face_label_cluster(G, f)[3] == (2, 4)
    assert len(move_orbit(G, f)) == 2


@pytest.mark.parametrize("kn", [(2, 4), (2, 5), (3, 6)])
def test_invariance(kn):
    for f in enumerate_cells(*kn):
        assert check_move_invariance(PlabicGraph.from_affine(f))
