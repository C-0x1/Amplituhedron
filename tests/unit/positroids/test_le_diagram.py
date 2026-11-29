import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.le_diagram import LeDiagram, enumerate_le_diagrams


def test_counts():
    assert [len(enumerate_le_diagrams(k, n)) for k, n in [(1, 3), (2, 4), (2, 5)]] == [7, 33, 131]
    full = [d for d in enumerate_le_diagrams(2, 4) if d.dimension == 4]
    assert len(full) == 1 and full[0].shape == (2, 2)


@pytest.mark.slow
def test_count_36():
    assert len(enumerate_le_diagrams(3, 6)) == 883


def test_validation_and_labels():
    with pytest.raises(ValidationError):
        LeDiagram(((0, 1), (1, 0)), 4)
    assert LeDiagram(((1, 0), (0, 1)), 4).dimension == 2
    with pytest.raises(ValidationError):
        LeDiagram(((1,), (1, 1)), 4)
    with pytest.raises(ValidationError):
        LeDiagram(((1, 1, 1),), 3)
    d = LeDiagram(((1, 1), (1, 1)), 4)
    assert d.row_labels == (1, 2) and d.column_labels == {2: 3, 1: 4} and d.pivots == (1, 2)
    e = LeDiagram(((1,), ()), 4)
    assert e.row_labels == (2, 4) and e.column_labels == {2: 1, 1: 3} and e.to_ascii() == "+\n."
