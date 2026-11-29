from fractions import Fraction

import numpy as np
import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import dumps, from_jsonable, load_json, loads, save_json
from amplituhedron.core.status import Provenance, Status

X = sympy.Symbol("x")
CASES = [
    Fraction(3, 7),
    (1, (2, 3)),
    frozenset({(1, 2)}),
    {(1, 2): Fraction(1, 2)},
    X**2 + 1,
    Provenance(Status.EXACT, "m", ("a",), ("R",)),
    {"k": [Fraction(1, 3), (1, 2), {"z": 1 + 2j}]},
]


@pytest.mark.parametrize("obj", CASES, ids=[type(c).__name__ + str(i) for i, c in enumerate(CASES)])
def test_round_trip(obj):
    assert loads(dumps(obj)) == obj


def test_arrays_paths_and_files(tmp_path):
    arr = np.arange(6).reshape(2, 3)
    back = loads(dumps(arr))
    assert np.array_equal(back, arr) and back.dtype == arr.dtype
    assert loads(dumps(np.float64(0.5))) == 0.5 and loads(dumps(Status.EXACT)) == "exact"
    save_json({"p": Fraction(1, 2)}, tmp_path / "x.json")
    assert load_json(tmp_path / "x.json") == {"p": Fraction(1, 2)}


def test_mpf():
    import mpmath

    assert loads(dumps(mpmath.mpf("1.5"))) == mpmath.mpf("1.5")


def test_rejections():
    with pytest.raises(ValidationError):
        from_jsonable({"$dataclass": "os:stat_result", "fields": {}})
    with pytest.raises(ValidationError):
        dumps(object())
