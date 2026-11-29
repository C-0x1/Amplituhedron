import pytest

from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.necklace import necklace_from_affine
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.positroids.plabic_faces import boundary_face_labels, face_label_cluster, face_labels, faces


@pytest.mark.parametrize("kn", [(2, 4), (2, 5), (3, 6)])
def test_labels(kn):
    for f in enumerate_cells(*kn):
        G = PlabicGraph.from_affine(f)
        labels = face_labels(G, f)
        assert len(labels) == len(faces(G)) == G.counts()["faces"]
        assert all(len(L) == kn[0] for L in labels)
        assert boundary_face_labels(G, f) == set(necklace_from_affine(f))


def test_top_cell_clusters():
    f = (3, 4, 5, 6)
    assert face_label_cluster(PlabicGraph.from_affine(f), f) == [(1, 2), (1, 4), (2, 3), (2, 4), (3, 4)]
    g = (4, 5, 6, 7, 8, 9)
    expected = [
        (1, 2, 3),
        (1, 2, 6),
        (1, 3, 6),
        (1, 5, 6),
        (2, 3, 4),
        (2, 3, 5),
        (2, 3, 6),
        (3, 4, 5),
        (3, 5, 6),
        (4, 5, 6),
    ]
    assert face_label_cluster(PlabicGraph.from_affine(g), g) == expected
