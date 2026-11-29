from fractions import Fraction

from amplituhedron.grassmannian.boundary_detector import (
    boundary_distance,
    limiting_vanishing_set,
    near_zero_minors,
    scaled_minors,
    stratum_signature,
    track_path,
)


def family(t):
    return [[1, 1, 0, 0], [0, t, 1, 1]]


TS = [Fraction(1, 2**j) for j in range(1, 13)]


def test_limit_detection():
    assert limiting_vanishing_set(family, TS) == [(1, 2)]
    rows = track_path([family(t) for t in TS])
    distances = [r["boundary_distance"] for r in rows]
    assert all(a > b for a, b in zip(distances, distances[1:]))
    assert rows[0]["vanishing"] == [(3, 4)] and rows[-1]["near_zero"] == [(1, 2)]
    assert rows[0]["classification"] == "totally-nonnegative"


def test_signature_and_scaling():
    sig = stratum_signature(family(0))
    assert (1, 2) not in sig and (3, 4) not in sig and (1, 3) in sig
    C = [[1, 0, -1, -2], [0, 1, 3, 4]]
    assert scaled_minors(C)[(1, 4)] == 1 and boundary_distance(C) == Fraction(1, 4)
    assert scaled_minors([[7 * x for x in row] for row in C]) == scaled_minors(C)
    assert near_zero_minors(C) == [] and near_zero_minors(family(Fraction(1, 5000))) == [(1, 2)]
