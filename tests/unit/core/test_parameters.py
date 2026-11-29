import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.parameters import AmplituhedronParams


def test_derived():
    p = AmplituhedronParams(6, 2, 4)
    assert (
        p.dimension == 8
        and p.is_full
        and p.ambient_dim == 6
        and p.grassmannian_dim == 8
        and p.num_plucker == 15
    )
    assert AmplituhedronParams(5, 1, 2).is_polytope
    assert AmplituhedronParams(8, 1, 4).parity_dual() == AmplituhedronParams(8, 3, 4)
    assert p.label == "A(n=6,k=2,m=4)"


@pytest.mark.parametrize("args", [(5, 2, 4), (4, -1, 2), (4, 1, 0), (4, 1, 2, -1), (4.0, 1, 2)])
def test_invalid(args):
    with pytest.raises(ValidationError):
        AmplituhedronParams(*args)


def test_parity_needs_even_m():
    with pytest.raises(ValidationError):
        AmplituhedronParams(5, 1, 1).parity_dual()
