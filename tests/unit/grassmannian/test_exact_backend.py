import numpy as np

from amplituhedron.core.exact_linalg import det
from amplituhedron.core.rng import random_fraction_matrix
from amplituhedron.grassmannian.exact_backend import backend_name, benchmark_det, det_fast


def test_backend():
    assert backend_name() in {"flint", "fractions"}
    rng = np.random.default_rng(0)
    for _ in range(10):
        M = [[x / 3 for x in row] for row in random_fraction_matrix(rng, 5, 5)]
        assert det_fast(M) == det(M)
    report = benchmark_det(4, repeats=1)
    assert report["size"] == 4 and report["fractions_seconds"] >= 0
