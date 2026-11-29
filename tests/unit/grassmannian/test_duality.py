import pytest

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.subsets import k_subsets
from amplituhedron.grassmannian.duality import dual_minor_map, dual_point, orthogonal_complement
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.positivity import Positivity, classify
from amplituhedron.grassmannian.vandermonde import moment_matrix


def test_dual_is_positive_and_complementary():
    for k, n in [(2, 5), (3, 6), (1, 4), (2, 4)]:
        C = moment_matrix(range(1, n + 1), k)
        D = dual_point(C)
        assert len(D) == n - k and classify(D) is Positivity.TOTALLY_POSITIVE
        p, q = maximal_minors(C), maximal_minors(D)
        subsets = k_subsets(n, k)
        I0 = subsets[0]
        for J in subsets:
            assert p[I0] * q[dual_minor_map(J, n)] == p[J] * q[dual_minor_map(I0, n)]


def test_orthogonality_and_edge():
    C = [[1, 0, -1, -2], [0, 1, 3, 4]]
    for v in orthogonal_complement(C):
        assert all(sum(a * b for a, b in zip(row, v)) == 0 for row in C)
    with pytest.raises(DegeneracyError):
        orthogonal_complement([[1, 0], [0, 1]])
