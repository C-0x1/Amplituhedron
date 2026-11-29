from itertools import combinations

import sympy

from amplituhedron.cluster.adjacency import (
    adjacency_violations,
    check_symbol_adjacency,
    compatibility_table,
    compatible,
    gr2n_compatible,
    hexagon_letters,
)
from amplituhedron.cluster.exploration import explore
from amplituhedron.cluster.rectangles import rectangles_seed
from amplituhedron.grassmannian.minors import minor
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.integrals.symbols import Symbol

C = sample_positive(2, 6, "wide", 5).matrix
GRAPH = explore(rectangles_seed(C))
LETTERS = hexagon_letters()
VALUE = {d: minor(C, d) for d in LETTERS["mutable"] + LETTERS["frozen"]}


def test_compatibility_is_non_crossing():
    table = compatibility_table(GRAPH)
    assert len(LETTERS["mutable"]) == 9 and len(LETTERS["frozen"]) == 6
    assert {VALUE[d] for d in LETTERS["mutable"]} == GRAPH.variables
    for d1, d2 in combinations(LETTERS["mutable"], 2):
        expected = gr2n_compatible(d1, d2)
        assert compatible(VALUE[d1], VALUE[d2], GRAPH) == expected
        assert (frozenset((VALUE[d1], VALUE[d2])) in table) == expected
    assert len(table) == 21


def test_violations_are_reported():
    table = {frozenset(pair) for pair in combinations(LETTERS["mutable"], 2) if gr2n_compatible(*pair)}
    pairs = [((1, 3), (2, 4)), ((1, 3), (1, 4)), ((1, 3), (1, 3)), ((1, 2), (3, 5)), ((2, 5), (1, 4))]
    assert adjacency_violations(pairs, table) == [((1, 3), (2, 4)), ((2, 5), (1, 4))]
    assert adjacency_violations(pairs, table, mutable=[(1, 3), (1, 4)]) == []


def test_symbol_adjacency():
    table = {frozenset(pair) for pair in combinations(LETTERS["mutable"], 2) if gr2n_compatible(*pair)}
    good = [((1, 3), (1, 4), (1, 5)), ((1, 2), (2, 4), (2, 5))]
    assert check_symbol_adjacency(good, table) == {"adjacent": True, "violations": {}, "num_words": 2}
    bad = check_symbol_adjacency([*good, ((1, 3), (2, 4), (2, 5))], table, LETTERS["mutable"])
    assert not bad["adjacent"] and bad["violations"] == {((1, 3), (2, 4), (2, 5)): [((1, 3), (2, 4))]}
    p = {d: sympy.Symbol(f"p{d[0]}{d[1]}") for d in LETTERS["mutable"]}
    symbolic_table = {frozenset((p[a], p[b])) for a, b in (tuple(pair) for pair in table)}
    symbol = Symbol({(p[1, 3], p[1, 4]): 1, (p[1, 3], p[2, 4]): 2})
    report = check_symbol_adjacency(symbol, symbolic_table)
    assert report["num_words"] == 2 and list(report["violations"]) == [(p[1, 3], p[2, 4])]
