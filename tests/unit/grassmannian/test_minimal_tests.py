import numpy as np

from amplituhedron.grassmannian.matrices import random_point
from amplituhedron.grassmannian.minimal_tests import (
    is_totally_positive_fast,
    positivity_test_set,
    test_savings,
)
from amplituhedron.grassmannian.positivity import is_totally_positive
from amplituhedron.grassmannian.sampling import sample_many


def test_label_sets():
    assert set(positivity_test_set(2, 4)) == {(1, 2), (1, 3), (1, 4), (2, 3), (3, 4)}
    assert len(positivity_test_set(3, 6)) == 10 and len(positivity_test_set(2, 7)) == 11
    assert test_savings(3, 6) == {"full": 20, "minimal": 10, "ratio": 2.0}


def test_fast_test_is_sound_and_complete_on_samples():
    for k, n in [(2, 5), (3, 6)]:
        for s in sample_many(k, n, 10, "cauchy", seed=5):
            assert is_totally_positive_fast(s.matrix)
            assert is_totally_positive_fast([[-x for x in s.matrix[0]], *s.matrix[1:]])
    rng = np.random.default_rng(8)
    for _ in range(20):
        M = random_point(2, 5, rng)
        if is_totally_positive_fast(M):
            assert is_totally_positive(M)
    assert not is_totally_positive_fast([[0, 1, 1], [0, 1, 2]])
