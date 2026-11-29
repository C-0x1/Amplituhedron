from fractions import Fraction

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.physics.benchmarks import (
    Benchmark,
    list_benchmarks,
    register_benchmark,
    run_all_benchmarks,
    run_benchmark,
    unregister_benchmark,
)


def test_every_benchmark_passes():
    results = run_all_benchmarks()
    assert len(results) >= 9 and all(r.value["passed"] for r in results.values())
    assert results["pentagon-form"].value["value"] == Fraction(13, 18000)
    assert results["a622-strata"].status is Status.EXPERIMENTAL and results["r12345"].status is Status.EXACT
    assert results["m2-k2-n5"].provenance.references[0] == "ArkaniHamedThomasTrnka2018"


def test_registry_is_well_formed():
    entries = list_benchmarks()
    keys = [b.key for b in entries]
    assert len(keys) == len(set(keys)) >= 9 and keys == sorted(keys)
    assert all(b.reference_keys and b.title for b in entries)
    required = {"pentagon-form", "nmhv6-form", "r12345", "m2-k2-n5", "positroid-counts", "mhv-vs-bg"}
    assert required | {"nmhv-split-six", "six-term-identity", "bcj-n6"} <= set(keys)


def test_wrong_expected_value_is_reported():
    wrong = Benchmark("deliberately-wrong", "a wrong value", ("Postnikov2006",), lambda: 2 + 2, 5)
    register_benchmark(wrong)
    try:
        assert run_benchmark("deliberately-wrong").value["passed"] is False
        with pytest.raises(ValidationError):
            register_benchmark(wrong)
        fixed = Benchmark("deliberately-wrong", "a right value", ("Postnikov2006",), lambda: 2 + 2, 4)
        register_benchmark(fixed, replace=True)
        assert run_benchmark("deliberately-wrong").value["passed"] is True
    finally:
        unregister_benchmark("deliberately-wrong")
    assert "deliberately-wrong" not in [b.key for b in list_benchmarks()]


def test_errors():
    with pytest.raises(ValidationError):
        run_benchmark("no-such-benchmark")
    with pytest.raises(ValidationError):
        unregister_benchmark("no-such-benchmark")
    with pytest.raises(ValidationError):
        register_benchmark(Benchmark("no-references", "missing references", (), lambda: 1, 1))
