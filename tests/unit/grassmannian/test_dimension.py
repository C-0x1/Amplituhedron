from amplituhedron.grassmannian.dimension import (
    dimension_report,
    grassmannian_dimension,
    jacobian_rank,
    num_three_term_relations,
    plucker_embedding_dimension,
)


def test_counts():
    assert (
        grassmannian_dimension(2, 4),
        plucker_embedding_dimension(2, 4),
        num_three_term_relations(2, 4),
    ) == (4, 5, 1)
    assert (
        grassmannian_dimension(3, 6),
        plucker_embedding_dimension(3, 6),
        num_three_term_relations(3, 6),
    ) == (9, 19, 30)
    r = dimension_report(2, 6)
    assert r["amplituhedron_dimension"] == {1: 2, 2: 4, 4: 8} and dimension_report(2, 4)[
        "amplituhedron_dimension"
    ] == {1: 2, 2: 4}


def test_jacobian_rank():
    assert jacobian_rank(lambda t: [[1, 1, 1, 1], [t[0], t[1], t[2], t[3]]], [1, 2, 3, 4], (1, 2)) == 2
    assert jacobian_rank(lambda a: [[1, 0, a[0], a[1]], [0, 1, a[2], a[3]]], [1, 2, 3, 5], (1, 2)) == 4
