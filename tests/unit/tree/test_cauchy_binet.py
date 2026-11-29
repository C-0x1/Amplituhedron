from itertools import combinations, permutations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.tree.brackets import bracket
from amplituhedron.tree.cauchy_binet import (
    boundary_bracket_terms_nonnegative,
    bracket_from_expansion,
    expand_bracket,
    explain_positivity,
)
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.mapping import amplituhedron_map

Z = moment_curve_data([0, 1, 2, 3, 4], 4)
C2 = [[1, 0, -1, -2, -3], [0, 1, 2, 3, 4]]


def test_expansion_matches_bracket_m2():
    Y = amplituhedron_map(C2, Z)
    for labels in permutations(range(1, 6), 2):
        assert bracket_from_expansion(C2, Z, labels) == bracket(Y, Z, labels)
    terms = expand_bracket(C2, Z, (1, 2))
    assert [J for J, _p, _z in terms] == [(3, 4), (3, 5), (4, 5)]
    assert all(p > 0 and z > 0 for _J, p, z in terms)


def test_expansion_matches_bracket_m4():
    C = sample_positive(2, 7, seed=11).matrix
    Z7 = random_positive_data(7, 6, seed=12)
    Y = amplituhedron_map(C, Z7)
    for labels in list(combinations(range(1, 8), 4))[::3]:
        assert bracket_from_expansion(C, Z7, labels) == bracket(Y, Z7, labels)
    for i in range(1, 7):
        for j in range(i + 2, 7):
            assert boundary_bracket_terms_nonnegative(C, Z7, i, j)


def test_boundary_terms_and_explanation():
    assert all(boundary_bracket_terms_nonnegative(C2, Z, i) for i in range(1, 5))
    assert not boundary_bracket_terms_nonnegative([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0]], Z, 4)
    text = explain_positivity(C2, Z, (1, 2))
    assert text.startswith("<Y 1 2> = sum of 3 term(s)") and text.endswith("all terms are non-negative")
    assert str(bracket(amplituhedron_map(C2, Z), Z, (1, 2))) in text.splitlines()[0]
    assert "term(s) are negative" in explain_positivity(C2, Z, (1, 3))
    for i, j in [(5, None), (0, None), (1, 2), (3, 5)]:
        with pytest.raises(ValidationError):
            boundary_bracket_terms_nonnegative(C2, Z, i, j)
