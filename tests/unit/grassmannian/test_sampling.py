import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.grassmannian.positivity import Positivity, classify
from amplituhedron.grassmannian.sampling import (
    describe_distribution,
    sample_many,
    sample_positive,
    to_float_array,
)


@pytest.mark.parametrize("method", ["cauchy", "moment"])
def test_methods_give_positive_points(method):
    s = sample_positive(2, 5, method, seed=3)
    assert classify(s.matrix) is Positivity.TOTALLY_POSITIVE
    assert s == sample_positive(2, 5, method, seed=3) and s.method == method and s.seed == 3
    assert "not uniform" in describe_distribution(method)


@pytest.mark.parametrize("method", ["bridge", "wide"])
def test_bridge_methods(method):
    s = sample_positive(2, 5, method, seed=1)
    assert classify(s.matrix) is Positivity.TOTALLY_POSITIVE and len(s.parameters["alphas"]) == 6
    assert s == sample_positive(2, 5, method, seed=1) and "not uniform" in describe_distribution(method)


def test_wide_method_spreads_over_many_scales():
    alphas = [a for s in sample_many(2, 5, 30, "wide", seed=2) for a in s.parameters["alphas"]]
    assert min(alphas) < 1 / 16 and max(alphas) > 16


def test_many_and_errors():
    batch = sample_many(2, 5, 4, "cauchy", seed=1)
    assert len({str(s.matrix) for s in batch}) == 4
    assert [s.matrix for s in batch] == [s.matrix for s in sample_many(2, 5, 4, "cauchy", seed=1)]
    assert to_float_array(batch).shape == (4, 2, 5)
    with pytest.raises(ValidationError):
        sample_positive(2, 5, "nonsense")
    with pytest.raises(ValidationError):
        sample_positive(3, 3)
