"""A registry of documented reference calculations with literal expected values.

Each benchmark recomputes a known number from scratch, names the references it rests on and
reports whether the recomputed value equals the stored one.  Other parts of the package can add
entries with :func:`register_benchmark`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status

__all__ = [
    "Benchmark",
    "list_benchmarks",
    "register_benchmark",
    "run_all_benchmarks",
    "run_benchmark",
    "unregister_benchmark",
]
__features__ = ("R28", "R54")


@dataclass(frozen=True)
class Benchmark:
    """A reference calculation.

    Parameters
    ----------
    key
        Unique identifier.
    title
        One-line description.
    reference_keys
        Keys of the reference database.
    compute
        Function without arguments that recomputes the value.
    expected
        The stored value.
    status
        Status of the recomputed value.
    notes
        Conventions or inputs worth knowing.
    """

    key: str
    title: str
    reference_keys: tuple[str, ...]
    compute: Callable[[], object]
    expected: object
    status: Status = Status.EXACT
    notes: str = ""


_REGISTRY: dict[str, Benchmark] = {}


def register_benchmark(benchmark: Benchmark, replace: bool = False) -> Benchmark:
    """Add a benchmark to the registry (``replace=True`` overwrites an existing key)."""
    if benchmark.key in _REGISTRY and not replace:
        raise ValidationError(f"a benchmark with the key {benchmark.key!r} is already registered")
    if not benchmark.reference_keys:
        raise ValidationError("a benchmark must name at least one reference")
    _REGISTRY[benchmark.key] = benchmark
    return benchmark


def unregister_benchmark(key: str) -> None:
    """Remove a benchmark from the registry."""
    if key not in _REGISTRY:
        raise ValidationError(f"unknown benchmark {key!r}")
    del _REGISTRY[key]


def list_benchmarks() -> list[Benchmark]:
    """All registered benchmarks, sorted by key."""
    return [_REGISTRY[key] for key in sorted(_REGISTRY)]


def run_benchmark(key: str) -> Result[dict[str, Any]]:
    """Recompute one benchmark and compare with its stored value."""
    if key not in _REGISTRY:
        raise ValidationError(f"unknown benchmark {key!r}; known keys: {sorted(_REGISTRY)}")
    benchmark = _REGISTRY[key]
    value = benchmark.compute()
    report = {
        "key": key,
        "value": value,
        "expected": benchmark.expected,
        "passed": value == benchmark.expected,
    }
    provenance = Provenance(benchmark.status, benchmark.title, references=benchmark.reference_keys)
    return Result(report, provenance)


def run_all_benchmarks() -> dict[str, Result[dict[str, Any]]]:
    """Run every registered benchmark."""
    return {benchmark.key: run_benchmark(benchmark.key) for benchmark in list_benchmarks()}


def _pentagon() -> object:
    from amplituhedron.forms.polytope import canonical_function

    return canonical_function((15, 40, 130), [[1, t, t * t] for t in range(5)])


def _six_points() -> list[list[int]]:
    return [[t**e for e in range(5)] for t in range(6)]


def _nmhv6() -> object:
    from amplituhedron.physics.r_invariants import nmhv_tree

    return nmhv_tree((6, 15, 55, 225, 979), _six_points())


def _r12345() -> object:
    from amplituhedron.physics.r_invariants import r_invariant

    return r_invariant((6, 15, 55, 225, 979), _six_points(), 1, 2, 3, 4, 5)


def _six_term() -> object:
    from amplituhedron.physics.r_invariants import six_term_identity

    return six_term_identity((6, 15, 55, 225, 979), _six_points(), (1, 2, 3, 4, 5, 6))


def _m2() -> object:
    from amplituhedron.forms.amplituhedron_m2 import omega_m2

    Z = [[t**e for e in range(4)] for t in range(5)]
    return omega_m2([[-5, -20, -70, -254], [10, 30, 100, 354]], Z).value


def _positroid_counts() -> object:
    from amplituhedron.positroids.enumeration import count_cells

    return {
        f"{k},{n}": count_cells(k, n) for k, n in ((1, 3), (1, 4), (2, 4), (2, 5), (3, 5), (2, 6), (3, 6))
    }


def _mhv_vs_recursion() -> object:
    from amplituhedron.physics.berends_giele import standard_amplitude
    from amplituhedron.physics.kinematics import random_kinematics
    from amplituhedron.physics.parke_taylor import mhv_amplitude

    kin = random_kinematics(6, 7)
    return standard_amplitude(kin, (1, -1, 1, 1, -1, 1)) == mhv_amplitude(kin, 2, 5)


def _split_six() -> object:
    from amplituhedron.physics.berends_giele import nmhv_split_six, standard_amplitude
    from amplituhedron.physics.kinematics import random_kinematics

    kin = random_kinematics(6, 11)
    return standard_amplitude(kin, (-1, -1, -1, 1, 1, 1)) == nmhv_split_six(kin)


def _bcj() -> object:
    from amplituhedron.physics.identities import bcj_fundamental
    from amplituhedron.physics.kinematics import random_kinematics

    return bcj_fundamental(random_kinematics(6, 5)).value


def _cluster_counts() -> object:
    from amplituhedron.cluster.exploration import cluster_count

    return {f"{k},{n}": cluster_count(k, n) for k, n in ((2, 5), (2, 6), (2, 7), (3, 6), (3, 7))}


def _strata() -> object:
    from amplituhedron.tree.strata import candidate_strata

    strata = candidate_strata(2, 6, [[t**e for e in range(4)] for t in range(1, 7)], 2)
    return [len(strata[d]) for d in sorted(strata)]


_COUNTS = {"1,3": 7, "1,4": 15, "2,4": 33, "2,5": 131, "3,5": 131, "2,6": 473, "3,6": 883}
_POINT = "Z_t = (1, t, ..., t^4), t = 0..5, Y = (6, 15, 55, 225, 979)"

for _entry in (
    Benchmark(
        "pentagon-form",
        "canonical function of a pentagon",
        ("ArkaniHamedBaiLam2017",),
        _pentagon,
        Fraction(13, 18000),
        notes="Z_t = (1, t, t^2), t = 0..4, Y = (15, 40, 130)",
    ),
    Benchmark(
        "nmhv6-form",
        "six-point NMHV tree",
        ("ArkaniHamedTrnka2014",),
        _nmhv6,
        Fraction(13, 114048),
        notes=_POINT,
    ),
    Benchmark(
        "r12345",
        "the R-invariant [1,2,3,4,5]",
        ("MasonSkinner2009",),
        _r12345,
        Fraction(1, 1368576),
        notes=_POINT,
    ),
    Benchmark(
        "six-term-identity",
        "six-term identity of R-invariants",
        ("ArkaniHamedTrnka2014", "DrummondHenn2009"),
        _six_term,
        Fraction(0),
        notes=_POINT,
    ),
    Benchmark(
        "m2-k2-n5",
        "canonical function of the m = 2, k = 2, n = 5 amplituhedron",
        ("ArkaniHamedThomasTrnka2018", "ParisiShermanBennettWilliams2023"),
        _m2,
        Fraction(11, 4320000),
        notes="Z_t = (1, t, t^2, t^3), t = 0..4, Y = C Z with C = [[1,0,-1,-2,-3],[0,1,2,3,4]]",
    ),
    Benchmark(
        "positroid-counts",
        "numbers of cells of non-negative Grassmannians",
        ("Postnikov2006", "Williams2005"),
        _positroid_counts,
        _COUNTS,
        notes="keys are 'k,n'",
    ),
    Benchmark(
        "mhv-vs-bg",
        "Berends-Giele recursion against the Parke-Taylor formula",
        ("ParkeTaylor1986", "BerendsGiele1988"),
        _mhv_vs_recursion,
        True,
        notes="six points, negative helicities 2 and 5, seeded kinematics",
    ),
    Benchmark(
        "nmhv-split-six",
        "split-helicity six-gluon NMHV amplitude against its closed form",
        ("ManganoParkeXu1988", "Dixon1996"),
        _split_six,
        True,
        notes="seeded six-point kinematics",
    ),
    Benchmark(
        "bcj-n6",
        "fundamental BCJ relation at six points",
        ("BernCarrascoJohansson2008",),
        _bcj,
        True,
        notes="seeded six-point kinematics",
    ),
    Benchmark(
        "cluster-counts",
        "numbers of clusters of Grassmannian cluster algebras",
        ("Scott2006", "FominZelevinsky2002"),
        _cluster_counts,
        {"2,5": 5, "2,6": 14, "2,7": 42, "3,6": 50, "3,7": 833},
        notes="keys are 'k,n'; exploration from the rectangles seed at a generic point",
    ),
    Benchmark(
        "a622-strata",
        "numbers of strata of the amplituhedron with n = 6, k = 2, m = 2",
        ("LukowskiMoerman2021", "Lukowski2019"),
        _strata,
        [15, 30, 21, 6, 1],
        Status.EXPERIMENTAL,
        "counts by dimension 0..4, interior included",
    ),
):
    register_benchmark(_entry)
