"""Property testing: named mathematical properties checked on seeded random cases, with counterexamples.

A property pairs a *strategy* (a function that draws one case from a seeded generator) with a *predicate*
(a function that returns ``True`` when the case satisfies the property). :func:`run_property` draws the
cases from per-case seeds derived from one master seed, so any failure can be replayed exactly. A passing
run is evidence over the sampled cases only and is reported with the status ``experimental``.

Hypothesis strategies (:func:`positive_matrices`, :func:`cells`, :func:`kinematics`) are available when the
``dev`` extra is installed, for use inside Hypothesis tests.

Examples
--------
>>> result = run_property("necklace_roundtrip", trials=10, seed=1)
>>> result.value["passed"], result.value["checked"]
(True, 10)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from amplituhedron.core.errors import DegeneracyError, ValidationError, require
from amplituhedron.core.rng import make_rng, spawn_seeds
from amplituhedron.core.serialization import to_jsonable
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.forms.amplituhedron_k1 import omega_k1
from amplituhedron.grassmannian.plucker import plucker_coordinates, relation_violations
from amplituhedron.grassmannian.positivity import Positivity, classify
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.grassmannian.transformations import cyclic_shift
from amplituhedron.physics.kinematics import random_kinematics, validate_kinematics
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.necklace import affine_from_necklace, is_necklace, necklace_from_affine
from amplituhedron.tree.external_data import moment_curve_data

__all__ = [
    "Property",
    "cells",
    "get_property",
    "kinematics",
    "positive_matrices",
    "properties",
    "property_test",
    "run_property",
    "unregister_property",
]
__features__ = ("R44",)

Strategy = Callable[[np.random.Generator], Any]
Predicate = Callable[[Any], bool]
_SAMPLING_METHODS = ("cauchy", "moment", "bridge")


@dataclass(frozen=True)
class Property:
    """A registered property: a name, a description, a case strategy and a predicate."""

    name: str
    description: str
    strategy: Strategy
    predicate: Predicate


_REGISTRY: dict[str, Property] = {}


def property_test(
    name: str, strategy: Strategy, description: str = "", replace: bool = False
) -> Callable[[Predicate], Predicate]:
    """Register a predicate as a named property. Use as a decorator.

    Parameters
    ----------
    name:
        Unique registry name.
    strategy:
        Function that draws one case from a seeded ``numpy`` generator.
    description:
        One sentence stating the mathematical claim.
    replace:
        Allow an existing name to be overwritten.

    Raises
    ------
    ValidationError
        If the name is taken and ``replace`` is false.

    Examples
    --------
    >>> from amplituhedron.research.property_testing import property_test, unregister_property
    >>> @property_test("doc_always_true", lambda rng: int(rng.integers(0, 5)), "trivially true")
    ... def _always(case):
    ...     return case >= 0
    >>> run_property("doc_always_true", trials=3, seed=0).value["passed"]
    True
    >>> unregister_property("doc_always_true")
    """

    def register(predicate: Predicate) -> Predicate:
        if name in _REGISTRY and not replace:
            raise ValidationError(f"property {name!r} is already registered")
        _REGISTRY[name] = Property(name=name, description=description, strategy=strategy, predicate=predicate)
        return predicate

    return register


def unregister_property(name: str) -> None:
    """Remove a registered property.

    Raises
    ------
    ValidationError
        If no property has that name.
    """
    if name not in _REGISTRY:
        raise ValidationError(f"no property named {name!r}")
    del _REGISTRY[name]


def get_property(name: str) -> Property:
    """The registered property with the given name.

    Raises
    ------
    ValidationError
        If no property has that name.
    """
    if name not in _REGISTRY:
        raise ValidationError(f"no property named {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def properties() -> tuple[str, ...]:
    """The registered property names, sorted."""
    return tuple(sorted(_REGISTRY))


def run_property(name: str, trials: int = 100, seed: int = 0) -> Result[dict[str, Any]]:
    """Check a property on ``trials`` seeded cases and stop at the first counterexample.

    Parameters
    ----------
    name:
        A registered property name.
    trials:
        Number of cases to draw; at least 1.
    seed:
        Master seed. Each case uses its own seed derived from it, so a case can be replayed.

    Returns
    -------
    Result
        A dictionary with ``name``, ``trials``, ``checked``, ``passed``, ``counterexample`` (the case as
        JSON-compatible data, or ``None``), ``case_seed`` and ``error`` (text of any exception raised by the
        predicate, or ``None``).

    Raises
    ------
    ValidationError
        If the property is unknown or ``trials`` is below 1.
    """
    prop = get_property(name)
    if trials < 1:
        raise ValidationError("trials must be at least 1")
    counterexample: Any = None
    case_seed: int | None = None
    error: str | None = None
    checked = 0
    for case_seed_candidate in spawn_seeds(seed, trials):
        checked += 1
        case = prop.strategy(make_rng(case_seed_candidate))
        try:
            holds = bool(prop.predicate(case))
        except Exception as exc:  # the predicate's exception is the counterexample's error
            holds, error = False, f"{type(exc).__name__}: {exc}"
        if not holds:
            counterexample, case_seed = to_jsonable(case), case_seed_candidate
            break
    passed = counterexample is None and error is None
    value: dict[str, Any] = {
        "name": name,
        "trials": trials,
        "checked": checked,
        "seed": seed,
        "passed": passed,
        "counterexample": counterexample,
        "case_seed": case_seed,
        "error": error,
    }
    provenance = Provenance(
        status=Status.EXPERIMENTAL,
        method="seeded randomized property testing with exact arithmetic on the sampled cases",
        assumptions=(f"{checked} sampled cases; a pass is not a proof",),
    )
    return Result(value=value, provenance=provenance)


def _draw_grassmannian(rng: np.random.Generator, k_range: tuple[int, int], n_range: tuple[int, int]) -> dict:
    k = int(rng.integers(k_range[0], k_range[1] + 1))
    n = int(rng.integers(max(n_range[0], k + 1), n_range[1] + 1))
    method = _SAMPLING_METHODS[int(rng.integers(0, len(_SAMPLING_METHODS)))]
    return {"k": k, "n": n, "method": method, "seed": int(rng.integers(0, 2**31 - 1))}


def _positive_matrix(case: dict, method: str | None = None) -> list[list]:
    return sample_positive(case["k"], case["n"], method or case["method"], case["seed"]).matrix


def _strategy_grassmannian(rng: np.random.Generator) -> dict:
    return _draw_grassmannian(rng, (1, 3), (3, 6))


def _strategy_cell(rng: np.random.Generator) -> dict:
    n = int(rng.integers(2, 6))
    k = int(rng.integers(1, n + 1))
    cells_kn = enumerate_cells(k, n)
    return {"k": k, "n": n, "index": int(rng.integers(0, len(cells_kn)))}


def _strategy_kinematics(rng: np.random.Generator) -> dict:
    return {"n": int(rng.integers(4, 9)), "seed": int(rng.integers(0, 2**31 - 1))}


def _strategy_form(rng: np.random.Generator) -> dict:
    return {"n": int(rng.integers(4, 7)), "m": 2, "seed": int(rng.integers(0, 2**31 - 1))}


@property_test("plucker_relations", _strategy_grassmannian, "Plücker coordinates satisfy the relations.")
def _check_plucker(case: dict) -> bool:
    p = plucker_coordinates(_positive_matrix(case))
    return not relation_violations(p, case["n"], case["k"])


@property_test("necklace_roundtrip", _strategy_cell, "Necklaces of a positroid cell round-trip exactly.")
def _check_necklace(case: dict) -> bool:
    w = enumerate_cells(case["k"], case["n"])[case["index"]]
    neck = necklace_from_affine(w)
    return is_necklace(neck) and affine_from_necklace(neck).values == w.values


@property_test("bridge_positivity", _strategy_grassmannian, "Bridge sampling yields totally positive points.")
def _check_bridge(case: dict) -> bool:
    return classify(_positive_matrix(case, "bridge")) == Positivity.TOTALLY_POSITIVE


@property_test(
    "shift_preserves_positivity",
    _strategy_grassmannian,
    "The cyclic shift of a totally positive matrix is totally positive.",
)
def _check_shift(case: dict) -> bool:
    return classify(cyclic_shift(_positive_matrix(case))) == Positivity.TOTALLY_POSITIVE


@property_test("momentum_conservation", _strategy_kinematics, "Random kinematics conserve momentum.")
def _check_momentum(case: dict) -> bool:
    kin = random_kinematics(case["n"], case["seed"])
    return bool(validate_kinematics(kin).value["valid"])


@property_test(
    "form_independence",
    _strategy_form,
    "The k = 1 canonical function of the moment-curve data does not depend on the fan reference.",
)
def _check_form(case: dict) -> bool:
    n, m = case["n"], case["m"]
    rng = make_rng(case["seed"])
    Z = moment_curve_data(range(1, n + 1), m + 1)
    weights = [int(rng.integers(1, 10)) for _ in range(n)]
    Y = [sum(w * row[j] for w, row in zip(weights, Z, strict=True)) for j in range(m + 1)]
    values = []
    for reference in range(1, n + 1):
        try:
            values.append(omega_k1(Y, Z, ref=reference).value)
        except DegeneracyError:
            continue
    return len(set(values)) <= 1


def _strategies() -> Any:
    hypothesis = require("hypothesis", "dev")
    return hypothesis.strategies


def positive_matrices(k: int, n: int) -> Any:
    """A Hypothesis strategy of totally positive ``k x n`` matrices.

    Raises
    ------
    OptionalDependencyError
        If Hypothesis is not installed.
    """
    st = _strategies()
    return st.integers(0, 2**31 - 1).map(lambda seed: sample_positive(k, n, "cauchy", seed).matrix)


def cells(k: int, n: int) -> Any:
    """A Hypothesis strategy of positroid cells of ``Gr>=0(k, n)``.

    Raises
    ------
    OptionalDependencyError
        If Hypothesis is not installed.
    """
    st = _strategies()
    return st.sampled_from(enumerate_cells(k, n))


def kinematics(n: int) -> Any:
    """A Hypothesis strategy of momentum-conserving kinematics with ``n`` particles.

    Raises
    ------
    OptionalDependencyError
        If Hypothesis is not installed.
    """
    st = _strategies()
    return st.integers(0, 2**31 - 1).map(lambda seed: random_kinematics(n, seed))
