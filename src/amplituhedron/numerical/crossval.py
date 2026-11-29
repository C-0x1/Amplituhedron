"""Independent algorithms for the same task, compared pairwise, with timings and agreement reports."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter
from typing import Any

import numpy as np

from amplituhedron.core.errors import AmplituhedronError, ValidationError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.core.exact_linalg import det_bareiss
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_float
from amplituhedron.forms.amplituhedron_k1 import omega_k1
from amplituhedron.numerical.precision import det_mp
from amplituhedron.positroids.boundaries import boundaries_by_matroids, boundary_cells
from amplituhedron.positroids.cell_dimension import (
    dimension_by_jacobian,
    dimension_by_le,
    dimension_by_length,
    dimension_by_rank_conditions,
)
from amplituhedron.positroids.from_matrix import affine_from_matrix, affine_via_necklace

__all__ = [
    "NOT_APPLICABLE",
    "cross_validate",
    "get_method",
    "methods",
    "register_method",
    "unregister_method",
]
__features__ = ("R42", "R37", "C4")

FLOAT_TOLERANCE = 1e-9
_CAUGHT = (AmplituhedronError, ArithmeticError, ValueError, TypeError, np.linalg.LinAlgError)


class _NotApplicable:
    """Returned by a method that does not apply to the given arguments; it is excluded from comparison."""

    def __repr__(self) -> str:
        return "NOT_APPLICABLE"


NOT_APPLICABLE: Any = _NotApplicable()


@dataclass(frozen=True)
class _Method:
    name: str
    fn: Callable[..., Any]
    exact: bool


_REGISTRY: dict[str, dict[str, _Method]] = {}


def register_method(task: str, name: str, fn: Callable[..., Any], exact: bool = True) -> None:
    """Add an algorithm for ``task``.  ``exact`` says whether it computes exact values.

    Raises
    ------
    ValidationError
        If the name is already registered for this task.
    """
    table = _REGISTRY.setdefault(task, {})
    if name in table:
        raise ValidationError(f"method {name!r} is already registered for task {task!r}")
    table[name] = _Method(name, fn, exact)


def unregister_method(task: str, name: str) -> None:
    """Remove a previously registered method (used to clean up experimental registrations)."""
    table = _REGISTRY.get(task, {})
    if name not in table:
        raise ValidationError(f"no method {name!r} is registered for task {task!r}")
    del table[name]


def methods(task: str) -> tuple[str, ...]:
    """Names of the methods registered for ``task``, in registration order."""
    if task not in _REGISTRY:
        raise ValidationError(f"no methods are registered for task {task!r}")
    return tuple(_REGISTRY[task])


def get_method(task: str, name: str) -> tuple[Callable[..., Any], bool]:
    """The function registered as ``name`` for ``task`` and whether it is exact.

    Examples
    --------
    >>> fn, exact = get_method("det", "bareiss")
    >>> fn([[2, 0], [0, 3]]), exact
    (Fraction(6, 1), True)
    """
    table = _REGISTRY.get(task)
    if not table or name not in table:
        raise ValidationError(f"no method {name!r} is registered for task {task!r}")
    return table[name].fn, table[name].exact


def _is_exact_number(x: Any) -> bool:
    return isinstance(x, (Fraction, int, np.integer)) and not isinstance(x, bool)


def _as_real(x: Any) -> float | None:
    if isinstance(x, (bool, str)):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _default_compare(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_default_compare(x, y) for x, y in zip(a, b, strict=True))
    if _is_exact_number(a) and _is_exact_number(b):
        return Fraction(a) == Fraction(b)
    real_a, real_b = _as_real(a), _as_real(b)
    if real_a is not None and real_b is not None:
        return abs(real_a - real_b) <= FLOAT_TOLERANCE * max(1.0, abs(real_a))
    return bool(a == b)


def cross_validate(
    task: str, *args: Any, compare: Callable[[Any, Any], bool] | None = None
) -> Result[dict[str, Any]]:
    """Run every method registered for ``task`` on ``args`` and compare all pairs of answers.

    Exact integers and rationals must match exactly; other numbers must agree to a relative
    tolerance of ``1e-9``.  Two methods that disagree, and any method that raises an error, are listed.
    The status is exact only when every method is exact and all answers agree.

    Examples
    --------
    >>> report = cross_validate("cell_of_matrix", [[1, 1, 1, 1], [0, 1, 2, 3]])
    >>> report.value["agree"], report.status.value
    (True, 'exact')
    """
    table = _REGISTRY.get(task)
    if not table:
        raise ValidationError(f"no methods are registered for task {task!r}")
    same = compare or _default_compare
    values: dict[str, Any] = {}
    failures: dict[str, str] = {}
    timings: dict[str, float] = {}
    for name, method in table.items():
        started = perf_counter()
        try:
            answer = method.fn(*args)
        except _CAUGHT as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"
        else:
            if answer is not NOT_APPLICABLE:
                values[name] = answer
        timings[name] = perf_counter() - started
    names = list(values)
    disagreements: list[tuple[str, str]] = []
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            if not same(values[first], values[second]):
                disagreements.append((first, second))
    for failed in failures:
        disagreements.extend((failed, other) for other in names)
    agree = not disagreements and not failures
    all_exact = all(method.exact for method in table.values())
    status = Status.EXACT if agree and all_exact else Status.NUMERIC
    report = {
        "task": task,
        "methods": list(table),
        "values": values,
        "failures": failures,
        "timings_seconds": timings,
        "agree": agree,
        "disagreements": disagreements,
    }
    return Result(report, Provenance(status, f"cross-validation of {len(table)} methods for {task}"))


def _fan_at(reference: int) -> Callable[[Any, Any], Any]:
    def fan(Y: Any, Z: Any) -> Any:
        if reference > len(Z):
            return NOT_APPLICABLE
        return omega_k1(Y, Z, ref=reference).value

    return fan


def _register_builtin() -> None:
    register_method("det", "exact_fraction", exact_det)
    register_method("det", "bareiss", det_bareiss)
    register_method("det", "mpmath", lambda M: det_mp(M, digits=50), exact=False)
    register_method("det", "numpy", lambda M: float(np.linalg.det(to_float(M))), exact=False)

    register_method("cell_dimension", "length", dimension_by_length)
    register_method("cell_dimension", "le_diagram", dimension_by_le)
    register_method("cell_dimension", "rank_conditions", dimension_by_rank_conditions)
    register_method("cell_dimension", "jacobian", lambda f: dimension_by_jacobian(f), exact=False)

    register_method("cell_of_matrix", "rank_route", affine_from_matrix)
    register_method("cell_of_matrix", "necklace_route", affine_via_necklace)

    register_method("canonical_function_k1", "fan_auto", lambda Y, Z: omega_k1(Y, Z).value)
    for reference in range(1, 9):
        register_method("canonical_function_k1", f"fan_ref_{reference}", _fan_at(reference))

    register_method("boundaries", "bruhat_rule", lambda f, cells: tuple(sorted(boundary_cells(f))))
    register_method(
        "boundaries", "matroid_containment", lambda f, cells: tuple(boundaries_by_matroids(f, cells))
    )


_register_builtin()
