from amplituhedron.positroids.matroid import (
    bases_from_matrix,
    coloops,
    dual_bases,
    is_matroid,
    loops,
    rank_of,
    restrict_bases,
    shift_bases,
    uniform_bases,
)

C2 = [[1, 1, 0, 0], [0, 0, 1, 1]]
C3 = [[1, 0, 0, 2, 0], [0, 1, 0, 3, 0]]


def test_bases_loops_coloops():
    b = bases_from_matrix(C2)
    assert b == {(1, 3), (1, 4), (2, 3), (2, 4)} and loops(b, 4) == [] and coloops(b, 4) == []
    assert loops(bases_from_matrix(C3), 5) == [3, 5]
    assert coloops(bases_from_matrix([[1, 0, 0], [0, 1, 1]]), 3) == [1]
    assert rank_of(b, (1, 2)) == 1 and rank_of(b, (1, 3, 4)) == 2


def test_axioms_and_operations():
    assert is_matroid(uniform_bases(2, 4)) and not is_matroid({(1, 2), (3, 4)}) and not is_matroid([])
    assert dual_bases(uniform_bases(2, 5), 5) == uniform_bases(3, 5)
    assert shift_bases({(1, 4)}, 4) == {(1, 2)}
    assert restrict_bases(bases_from_matrix(C2), (1, 2, 3)) == {(1, 3), (2, 3)}
