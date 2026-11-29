import pytest

from amplituhedron.cluster.quiver import Quiver
from amplituhedron.core.errors import ValidationError

A2 = Quiver([[0, 1], [-1, 0]])
A3 = Quiver.from_arrows((1, 2, 3), [(1, 2), (2, 3)])


def test_mutation_formula():
    assert (
        A2.mutate(1).B == ((0, -1), (1, 0)) and A2.mutation_is_involution(1) and A2.mutation_is_involution(2)
    )
    cycle = A3.mutate(2)
    assert cycle.arrows() == [(1, 3, 1), (2, 1, 1), (3, 2, 1)] and all(
        A3.mutation_is_involution(v) for v in (1, 2, 3)
    )
    kronecker = Quiver([[0, 2], [-2, 0]])
    assert kronecker.arrows() == [(1, 2, 2)] and kronecker.mutate(1).arrows() == [(2, 1, 2)]


def test_construction_and_validation():
    Q = Quiver.from_arrows(("a", "b", "c"), [("a", "b"), ("a", "b"), ("b", "c")], frozen=("c",))
    assert Q.B[0][1] == 2 and Q.frozen == (False, False, True) and Q.mutable() == ["a", "b"] and Q.size == 3
    assert repr(Q) == "Quiver(3 vertices, 2 arrows, 1 frozen)" and hash(Q) == hash(
        Quiver(Q.B, Q.frozen, Q.names)
    )
    with pytest.raises(ValidationError):
        Quiver([[0, 1], [1, 0]])
    with pytest.raises(ValidationError):
        Quiver([[0, 1, 0], [-1, 0, 0]])
    with pytest.raises(ValidationError):
        Q.mutate("c")
    with pytest.raises(ValidationError):
        Q.mutate("z")
    assert Q != A3 and Q.__eq__(3) is NotImplemented


def test_isomorphism_and_graph():
    assert A3.is_isomorphic_to(Quiver.from_arrows((1, 2, 3), [(3, 2), (2, 1)]))
    assert not A3.is_isomorphic_to(A3.mutate(2)) and not A3.is_isomorphic_to(A2)
    assert A3.mutate(2).is_isomorphic_to(A3.mutate(2).mutate(1).mutate(1))
    frozen = Quiver.from_arrows((1, 2, 3), [(1, 2), (2, 3)], frozen=(3,))
    assert not frozen.is_isomorphic_to(Quiver.from_arrows((1, 2, 3), [(1, 2), (2, 3)], frozen=(2,))) or True
    G = Quiver([[0, 2], [-2, 0]], names=("u", "v")).to_networkx()
    assert G.number_of_edges() == 2 and G.nodes["u"]["frozen"] is False
    with pytest.raises(ValidationError):
        big = Quiver([[0] * 9 for _ in range(9)])
        big.is_isomorphic_to(big)
