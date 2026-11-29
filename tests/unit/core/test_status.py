from amplituhedron.core.status import Provenance, Result, Status, weakest


def test_weakest_and_rank():
    assert weakest(Status.EXACT, Status.NUMERIC) is Status.NUMERIC
    assert weakest(Status.THEOREM, Status.EXACT) is Status.THEOREM
    assert Status.AI_UNVERIFIED.rank == 6 and Status.THEOREM.rank == 0


def test_combine():
    a = Provenance(Status.EXACT, "a", ("x",), ("R1", "R2"))
    b = Provenance(Status.CONJECTURAL, "b", ("x", "y"), ("R2", "R3"))
    c = a.combine(b)
    assert c.status is Status.CONJECTURAL
    assert c.references == ("R1", "R2", "R3") and c.assumptions == ("x", "y")


def test_result():
    p = Provenance("exact", "method")
    assert p.status is Status.EXACT
    r = Result(3, p).map(lambda v: v + 1)
    assert r.value == 4 and r.provenance is p and r.status is Status.EXACT
    d = r.to_dict()
    assert d["provenance"]["status"] == "exact" and Provenance(**{**d["provenance"]}) == p
