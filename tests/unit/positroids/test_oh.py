from amplituhedron.positroids.matroid import is_matroid, uniform_bases
from amplituhedron.positroids.oh import bases_from_necklace, bases_of_cell, is_positroid, positroid_envelope


def test_bases():
    assert bases_of_cell((2, 5, 4, 7)) == {(1, 3), (1, 4), (2, 3), (2, 4)}
    assert bases_of_cell((3, 4, 5, 6)) == uniform_bases(2, 4)
    assert bases_from_necklace(((1, 2), (2, 3), (3, 4), (1, 4))) == uniform_bases(2, 4)


def test_positroid_test():
    assert is_positroid(uniform_bases(2, 4), 4)
    crossing = {(1, 2), (1, 4), (2, 3), (3, 4)}
    assert is_matroid(crossing) and not is_positroid(crossing, 4)
    assert positroid_envelope(crossing, 4) == uniform_bases(2, 4)
    assert not is_positroid({(1, 2), (3, 4)}, 4)
