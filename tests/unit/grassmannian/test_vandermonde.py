import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.vandermonde import is_increasing, moment_matrix, vandermonde_minor


def test_minors_are_vandermonde():
    ts = [1, 2, 3, 4, 5]
    for I, v in maximal_minors(moment_matrix(ts, 3)).items():
        assert v == vandermonde_minor(ts, I) and v > 0


def test_validation():
    assert is_increasing([0, "1/2", 1]) and not is_increasing([1, 1, 2])
    with pytest.raises(ValidationError):
        moment_matrix([1, 3, 2], 2)
