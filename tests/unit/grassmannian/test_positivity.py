from amplituhedron.core.status import Status
from amplituhedron.grassmannian.positivity import (
    Positivity,
    classify,
    is_totally_nonnegative,
    is_totally_positive,
    positivity_report,
    vanishing_minors,
    violations,
)

C = [[1, 0, -1, -2], [0, 1, 3, 4]]


def test_classification():
    assert classify(C) is Positivity.TOTALLY_POSITIVE
    assert classify([[-x for x in C[0]], C[1]]) is Positivity.TOTALLY_POSITIVE
    B = [[1, 1, 0, 0], [0, 0, 1, 1]]
    assert classify(B) is Positivity.TOTALLY_NONNEGATIVE and vanishing_minors(B) == [(1, 2), (3, 4)]
    N = [[1, 0, 1, 0], [0, 1, 0, 1]]
    assert classify(N) is Positivity.NOT_POSITIVE and violations(N) == [((2, 3), -1)]
    assert is_totally_positive(C) and is_totally_nonnegative(B) and not is_totally_nonnegative(N)


def test_report():
    r = positivity_report(C)
    assert r.provenance.status is Status.EXACT and r.value["classification"] == "totally-positive"
    assert r.value["num_minors"] == 6 and r.value["num_zero"] == 0 and r.value["min_abs_nonzero"] == 1
    assert positivity_report([[-1, 0, 1, 2], [0, 1, 3, 4]]).value["global_sign"] == -1
    assert positivity_report([[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]]).provenance.assumptions
