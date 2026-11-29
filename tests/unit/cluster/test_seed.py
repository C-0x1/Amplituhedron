from fractions import Fraction

import pytest
import sympy

from amplituhedron.cluster.quiver import Quiver
from amplituhedron.cluster.seed import Seed, symbolic_seed
from amplituhedron.core.errors import ValidationError

A2 = Quiver([[0, 1], [-1, 0]])


def test_pentagon_recurrence():
    seed = symbolic_seed(A2)
    x1, x2 = seed.variables
    current, seen = seed, [frozenset(seed.cluster())]
    for step in range(5):
        current = current.mutate(1 if step % 2 == 0 else 2)
        seen.append(frozenset(current.cluster()))
    assert seen[5] == seen[0] and len(set(seen)) == 5
    assert current.variables == (x2, x1)
    variables = set().union(*seen)
    assert variables == {x1, x2, (x2 + 1) / x1, (x1 + x2 + 1) / (x1 * x2), (x1 + 1) / x2}


def test_mutation_is_an_involution():
    seed = Seed(A2, [Fraction(3), Fraction(5)])
    once = seed.mutate(1)
    assert once.variables == (Fraction(2), Fraction(5)) and once.mutate(1).variables == seed.variables
    assert once.mutate(1).quiver == seed.quiver and seed.exchange_polynomial(1) == 6


def test_a3_has_fourteen_clusters():
    start = symbolic_seed(Quiver.from_arrows((1, 2, 3), [(1, 2), (2, 3)]))
    seen, queue = {frozenset(start.cluster())}, [start]
    while queue:
        current = queue.pop()
        for v in (1, 2, 3):
            new = current.mutate(v)
            if frozenset(new.cluster()) not in seen:
                seen.add(frozenset(new.cluster()))
                queue.append(new)
    assert len(seen) == 14 and len(set().union(*seen)) == 9


def test_laurent_positivity():
    seed = symbolic_seed(A2)
    current = seed
    for step in range(5):
        v = 1 if step % 2 == 0 else 2
        assert current.laurent_check(v)
        current = current.mutate(v)
    x1, x2 = seed.variables
    assert not Seed(A2, [x1 - 1, x2]).laurent_check(1) and not Seed(A2, [x1, x2 - x1]).laurent_check(1)
    assert Seed(A2, [sympy.Integer(2), sympy.Integer(3)]).laurent_check(1)


def test_frozen_variables_and_x_coordinates():
    Q = Quiver.from_arrows(("a", "b", "f"), [("a", "b"), ("f", "a")], frozen=("f",))
    seed = Seed(Q, [Fraction(2), Fraction(3), Fraction(5)])
    assert seed.cluster() == (2, 3) and seed.mutate("a").variables[0] == Fraction(5 + 3, 2)
    assert seed.x_coordinates() == {"a": Fraction(5, 3), "b": Fraction(2)}
    with pytest.raises(ValidationError):
        Seed(Q, [1, 2])
    with pytest.raises(ValidationError):
        seed.mutate("f")
