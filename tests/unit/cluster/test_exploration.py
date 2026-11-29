import pytest

from amplituhedron.cluster.exploration import cluster_count, expected_counts, explore, is_finite_type
from amplituhedron.cluster.rectangles import rectangles_seed
from amplituhedron.core.errors import ValidationError
from amplituhedron.grassmannian.sampling import sample_positive


@pytest.mark.parametrize("k,n", [(2, 4), (2, 5), (2, 6), (2, 7), (3, 6)])
def test_cluster_counts(k, n):
    assert cluster_count(k, n) == expected_counts()[(k, n)]


def test_variables_of_gr26_are_plucker_coordinates():
    C = sample_positive(2, 6, "wide", 1).matrix
    graph = explore(rectangles_seed(C))
    assert graph.num_clusters == 14 and len(graph.variables) == 9 and graph.non_plucker_variables(C) == set()
    assert graph.complete and graph.graph.number_of_nodes() == 14 and graph.graph.number_of_edges() == 21
    assert all(degree == 3 for _node, degree in graph.graph.degree())


def test_gr36_has_two_non_plucker_variables():
    C = sample_positive(3, 6, "wide", 2).matrix
    graph = explore(rectangles_seed(C))
    assert (
        graph.num_clusters == 50 and len(graph.variables) == 16 and len(graph.non_plucker_variables(C)) == 2
    )
    assert all(v > 0 for v in graph.variables) and graph.graph.number_of_edges() == 100


@pytest.mark.slow
def test_gr37():
    C = sample_positive(3, 7, "wide", 3).matrix
    graph = explore(rectangles_seed(C))
    assert (
        graph.num_clusters == 833 and len(graph.variables) == 42 and len(graph.non_plucker_variables(C)) == 14
    )


def test_limit_and_finite_type():
    C = sample_positive(2, 6, "wide", 1).matrix
    partial = explore(rectangles_seed(C), limit=5)
    assert partial.num_clusters == 5 and not partial.complete
    assert is_finite_type(2, 9) and is_finite_type(3, 8) and is_finite_type(5, 8) and not is_finite_type(3, 9)
    assert not is_finite_type(4, 8)
    with pytest.raises(ValidationError):
        is_finite_type(1, 5)
    with pytest.raises(ValidationError):
        cluster_count(4, 8)
