from itertools import combinations

import numpy as np

from amplituhedron.core.exact_linalg import det
from amplituhedron.core.rng import random_fraction_matrix
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.tp_embedding import chart_matrix, embed, minor_correspondence


def test_minor_correspondence():
    rng = np.random.default_rng(2)
    for k, m in [(2, 3), (3, 3), (1, 4), (3, 2)]:
        A = random_fraction_matrix(rng, k, m)
        p = maximal_minors(embed(A))
        assert p[tuple(range(1, k + 1))] == 1
        for size in range(1, min(k, m) + 1):
            for rows in combinations(range(1, k + 1), size):
                for cols in combinations(range(1, m + 1), size):
                    minor = det([[A[r - 1][c - 1] for c in cols] for r in rows])
                    assert minor == p[minor_correspondence(rows, cols, k)]
        assert chart_matrix(embed(A)) == A
