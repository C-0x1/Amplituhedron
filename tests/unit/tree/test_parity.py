from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.tree.parity import parity_dual_params, parity_table, triangulation_sizes_match


def test_dual_parameters():
    dual = parity_dual_params(AmplituhedronParams(8, 1, 4))
    assert (dual.n, dual.k, dual.m) == (8, 3, 4)
    assert parity_dual_params(dual) == AmplituhedronParams(8, 1, 4)
    assert parity_dual_params(AmplituhedronParams(6, 2, 4)).k == 0


def test_sizes_match_for_even_m():
    for m in (2, 4):
        for n in range(m, 11):
            assert all(triangulation_sizes_match(n, k, m) for k in range(n - m + 1))


def test_table():
    table = parity_table(8, 4)
    assert [row["size"] for row in table] == [1, 10, 20, 10, 1]
    assert all(row["match"] and row["k"] + row["dual_k"] == 4 for row in table)
    assert [row["size"] for row in parity_table(6, 2)] == [1, 4, 6, 4, 1]
    assert [row["size"] for row in parity_table(5, 1)] == [1, 4, 6, 4, 1]
