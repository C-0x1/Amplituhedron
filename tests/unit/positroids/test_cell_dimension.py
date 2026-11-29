from amplituhedron.core.status import Status
from amplituhedron.positroids.cell_dimension import (
    cross_check_dimension,
    dimension_by_jacobian,
    dimension_by_le,
    dimension_by_length,
    dimension_by_rank_conditions,
    dimension_table,
)


def test_all_methods_agree():
    for k, n in [(2, 4), (2, 5)]:
        rows = dimension_table(k, n)
        assert all(r["agree"] for r in rows) and len(rows) in (33, 131)


def test_example():
    f = (2, 5, 4, 7)
    assert (
        dimension_by_length(f)
        == dimension_by_le(f)
        == dimension_by_jacobian(f)
        == dimension_by_rank_conditions(f)
        == 2
    )
    r = cross_check_dimension(f)
    assert r.value["agree"] and r.status is Status.EXACT
    assert dimension_by_jacobian((5, 6, 3, 4)) == 0
