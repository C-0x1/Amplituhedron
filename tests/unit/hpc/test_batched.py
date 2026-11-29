from fractions import Fraction

import numpy as np
import pytest

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.core.subsets import k_subsets
from amplituhedron.hpc.batched import brackets_batch, chunked, is_positive_batch, minors_batch, minors_float


def exact_minors(C):
    k, n = len(C), len(C[0])
    return [float(exact_det([[C[r][c - 1] for c in I] for r in range(k)])) for I in k_subsets(n, k)]


@pytest.mark.parametrize(("k", "n"), [(2, 6), (3, 7)])
def test_minors_float_agrees_with_exact_minors(k, n):
    rng = np.random.default_rng(11)
    C = [[int(v) for v in row] for row in rng.integers(-5, 6, size=(k, n))]
    approx = minors_float(C)
    exact = exact_minors(C)
    assert len(approx) == len(exact)
    scale = max(1.0, max(abs(v) for v in exact))
    assert np.max(np.abs(approx - np.array(exact))) <= 1e-9 * scale


def test_minors_batch_shape_and_agreement():
    rng = np.random.default_rng(3)
    stack = rng.standard_normal((5, 2, 6))
    minors = minors_batch(stack)
    assert minors.shape == (5, 15)
    assert np.allclose(minors[2], minors_float(stack[2]))
    with pytest.raises(DimensionError):
        minors_batch(np.zeros((2, 3)))


def test_positivity_and_brackets():
    stack = np.array([[[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, -1.0]]])
    assert is_positive_batch(stack).tolist() == [True, False]
    assert is_positive_batch(stack, tol=0.5).tolist() == [True, False]
    Ys = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    values = brackets_batch(Ys, np.eye(3), [(3,), (1,)])
    assert values.shape == (1, 2)
    assert values[0, 0] == pytest.approx(1.0)
    with pytest.raises(ValidationError):
        brackets_batch(Ys, np.eye(3), [(1, 2)])


def test_chunked_splits_and_validates():
    assert list(chunked(range(5), 2)) == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValidationError):
        list(chunked(range(3), 0))


def test_exact_fraction_entries_are_read_as_floats():
    minors = minors_float([[Fraction(1, 2), Fraction(1, 3), 1]])
    assert np.allclose(minors, [0.5, 1 / 3, 1.0])
    assert minors.shape == (3,)
