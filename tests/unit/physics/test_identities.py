import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.physics.identities import (
    bcj_fundamental,
    count_independent,
    cyclicity,
    kleiss_kuijf,
    reflection,
    run_all,
    shuffles,
    u1_decoupling,
)
from amplituhedron.physics.kinematics import Kinematics, random_kinematics


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_relations_hold_exactly(n):
    kin = random_kinematics(n, seed=20 + n)
    for check in (cyclicity, reflection, u1_decoupling, bcj_fundamental):
        result = check(kin)
        assert result.value and result.status is Status.EXACT
    report = run_all(kin)
    assert report["all_hold"] and report["kleiss_kuijf"].value and len(report) == 6


def test_kleiss_kuijf():
    kin = random_kinematics(5, seed=1)
    result = kleiss_kuijf(kin, (2,), (3, 4))
    assert result.value and result.provenance.references == ("KleissKuijf1989",)
    assert result.provenance.details["lhs"] == result.provenance.details["rhs"] != 0
    six = random_kinematics(6, seed=2)
    assert kleiss_kuijf(six, (2, 3), (4, 5)).value and kleiss_kuijf(six, (), (2, 3, 4, 5)).value
    with pytest.raises(ValidationError):
        kleiss_kuijf(kin, (2,), (3,))


def test_bcj_needs_momentum_conservation():
    kin = random_kinematics(5, seed=3)
    broken = Kinematics(kin.lam, kin.lamt[1:] + kin.lamt[:1])
    assert not bcj_fundamental(broken).value and u1_decoupling(broken).value


def test_counting_and_shuffles():
    assert count_independent(6) == {"cyclic": 120, "kk": 24, "bcj": 6}
    assert shuffles((1,), (2, 3)) == [(1, 2, 3), (2, 1, 3), (2, 3, 1)] and len(shuffles((1, 2), (3, 4))) == 6
    assert shuffles((), (1, 2)) == [(1, 2)]
    with pytest.raises(ValidationError):
        count_independent(2)
