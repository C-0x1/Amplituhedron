import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.equivalence import (
    are_equivalent,
    canonical_representative,
    orbit,
    orbit_classes,
    same_cell,
    to_cell,
)
from amplituhedron.positroids.le_diagram import LeDiagram


def test_orbits_24():
    classes = orbit_classes(2, 4)
    by_dim = {}
    for members in classes.values():
        by_dim.setdefault(members[0].dimension(), []).append(members)
    assert len(by_dim[4]) == 1 and len(by_dim[0]) == 2
    assert sum(len(m) for m in classes.values()) == 33
    assert len(orbit_classes(2, 4, "dihedral")) <= len(classes)


def test_equivalence_and_encodings():
    f = AffinePermutation((2, 5, 4, 7))
    assert are_equivalent(f, (4, 3, 6, 5)) and canonical_representative(f) == min(
        orbit(f), key=lambda g: g.values
    )
    assert len(orbit((3, 4, 5, 6), "dihedral+dual")) == 1
    necklace = ((1, 3), (2, 3), (1, 3), (1, 4))
    assert same_cell(f, necklace, [[1, 1, 0, 0], [0, 0, 1, 1]], (2, 5, 4, 7))
    assert not same_cell(f, (3, 4, 5, 6))
    assert to_cell(LeDiagram(((1, 1), (1, 1)), 4)).values == (3, 4, 5, 6)
    with pytest.raises(ValidationError):
        to_cell(3.5)
    with pytest.raises(ValidationError):
        orbit(f, "other")
