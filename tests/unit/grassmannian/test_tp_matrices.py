import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.grassmannian.positivity import Positivity, classify
from amplituhedron.grassmannian.tp_embedding import embed
from amplituhedron.grassmannian.tp_matrices import (
    all_minors,
    cauchy_matrix,
    initial_minors,
    is_totally_positive_matrix,
    random_tp_matrix,
    tp_by_initial_minors,
)


def test_cauchy():
    A = cauchy_matrix((1, 2, 3), (1, 2, 3))
    assert is_totally_positive_matrix(A) and tp_by_initial_minors(A)
    assert len(all_minors(A)) == 9 + 9 + 1 and len(initial_minors([[1, 2, 3], [4, 5, 6]])) == 6
    with pytest.raises(ValidationError):
        cauchy_matrix((2, 1), (1, 2))


def test_criterion_agrees_with_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(30):
        M = rng.integers(-3, 4, size=(3, 3)).tolist()
        assert tp_by_initial_minors(M) == is_totally_positive_matrix(M)
    for seed in range(10):
        A = random_tp_matrix(3, 3, np.random.default_rng(seed))
        assert tp_by_initial_minors(A) and is_totally_positive_matrix(A)
    assert tp_by_initial_minors([[1, 1], [1, 2]]) and not tp_by_initial_minors([[1, 2], [1, 1]])


def test_embedding_is_positive():
    assert classify(embed(random_tp_matrix(2, 3, np.random.default_rng(0)))) is Positivity.TOTALLY_POSITIVE
