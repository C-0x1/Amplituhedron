import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.exact_linalg import det, matmul
from amplituhedron.forms.amplituhedron_full import canonical_function_full, consecutive_factors
from amplituhedron.forms.simplex import simplex_function
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.tree.external_data import random_positive_data
from amplituhedron.tree.mapping import amplituhedron_map


@pytest.mark.parametrize(
    "n,k,m", [(6, 2, 4), (5, 3, 2), (7, 3, 4), (4, 2, 2), (4, 1, 3), (5, 2, 3), (3, 2, 1), (2, 1, 1)]
)
def test_positive_inside_and_factorisation(n, k, m):
    Z = random_positive_data(n, n, seed=n + m)
    for sample in sample_many(k, n, 4, "wide", seed=10 * n + k):
        Y = amplituhedron_map(sample.matrix, Z)
        factors = consecutive_factors(Y, Z, m)
        minors = maximal_minors(sample.matrix)
        consecutive = sorted(tuple(sorted((i + t) % n + 1 for t in range(k))) for i in range(n))
        assert sorted(factors) == sorted(minors[I] * det(Z) for I in consecutive)
        assert canonical_function_full(Y, Z, m) > 0


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_k1_is_the_simplex_function(m):
    Z = random_positive_data(m + 1, m + 1, seed=m)
    Y = [[sum(col) + j for j, col in enumerate(zip(*Z))]]
    assert canonical_function_full(Y, Z, m) == simplex_function(Y, Z, tuple(range(1, m + 2)))


def test_weight_and_errors():
    Z = random_positive_data(4, 4, seed=2)
    Y = amplituhedron_map(sample_many(2, 4, 1, seed=1)[0].matrix, Z)
    G = [[2, 1], [1, 3]]
    assert canonical_function_full(matmul(G, Y), Z, 2) == canonical_function_full(Y, Z, 2) / det(G) ** 4
    with pytest.raises(ValidationError):
        canonical_function_full(Y, random_positive_data(5, 4, seed=1), 2)
    with pytest.raises(DegeneracyError):
        canonical_function_full([Z[0], Z[1]], Z, 2)
