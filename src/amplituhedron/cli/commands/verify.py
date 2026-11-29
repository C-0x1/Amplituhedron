"""``amplituhedron verify``: a functional self-test of the installation.

The offline self-test needs no network and no key. It prints one ``PASS`` or ``FAIL`` line per item
and ends with ``SELF-TEST PASSED`` or ``SELF-TEST FAILED``:

* every sub-package imports;
* the feature registry is consistent with the catalogue;
* the positive Grassmannian Gr(2, 4) has 33 positroid cells;
* every benchmark of the benchmark library reproduces its reference value;
* the canonical function of the reference pentagon equals 13/18000;
* optional packages are reported as found or not installed (a missing one is never a failure);
* the assistant provider is named, with the name of its key variable but never a key.

With ``--live`` the end-to-end check of the assistant against the configured provider is appended
(see :mod:`amplituhedron.ai.live_check`); it sends a few small requests and needs an API key.
The exit code is ``0`` only when every item passed.

Examples
--------
::

    amplituhedron verify
    amplituhedron verify --json
    amplituhedron verify --live
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from amplituhedron.cli._parsing import EXIT_CHECK_FAILED, EXIT_OK, add_json, command, emit

__all__ = ["register", "run"]

_OPTIONAL_PACKAGES = (
    "matplotlib",
    "plotly",
    "ipywidgets",
    "sklearn",
    "fastapi",
    "jax",
    "pyvista",
    "flint",
    "gmpy2",
)
_PENTAGON = Fraction(13, 18000)


def register(subparsers: Any) -> None:
    """Attach the ``verify`` command."""
    parser = subparsers.add_parser("verify", help="functional self-test of the installation")
    parser.add_argument(
        "--live",
        action="store_true",
        help="also check the assistant against the configured provider (needs an API key)",
    )
    add_json(parser)
    parser.set_defaults(func=run)


def _item(name: str, check: Callable[[], str]) -> dict[str, Any]:
    """Run one check; a raised exception becomes a failed item with the error as its detail."""
    from amplituhedron.ai.secrets import redact

    try:
        detail, passed = check(), True
    except AssertionError as exc:
        detail, passed = str(exc), False
    except Exception as exc:  # the self-test reports any failure of the engines, whatever its type
        detail, passed = f"{type(exc).__name__}: {exc}", False
    return {"name": name, "passed": passed, "detail": redact(detail)}


def _subpackages() -> str:
    from amplituhedron.core.features import package_root

    names = sorted(
        path.name
        for path in package_root().iterdir()
        if path.is_dir() and (path / "__init__.py").is_file() and not path.name.startswith("_")
    )
    for name in names:
        importlib.import_module(f"amplituhedron.{name}")
    return f"{len(names)} sub-packages import"


def _feature_registry() -> str:
    from amplituhedron.core.features import feature_status, implemented_features, load_catalog

    known = [feature.id for feature in load_catalog()]
    assert len(known) == len(set(known)), "the feature catalogue lists an identifier twice"
    unknown = sorted(set(implemented_features()) - set(known))
    assert not unknown, f"modules declare features that are not in the catalogue: {unknown}"
    rows = feature_status()
    done = sum(1 for row in rows if row["status"] == "implemented")
    return f"{done} of {len(rows)} catalogue features implemented"


def _cell_count() -> str:
    from amplituhedron.positroids.enumeration import count_cells

    count = count_cells(2, 4)
    assert count == 33, f"count_cells(2, 4) returned {count}, expected 33"
    return "Gr(2, 4) has 33 positroid cells"


def _benchmarks() -> str:
    from amplituhedron.physics.benchmarks import run_all_benchmarks

    results = run_all_benchmarks()
    failed = sorted(key for key, result in results.items() if not result.value["passed"])
    assert not failed, f"benchmarks that do not reproduce their reference value: {failed}"
    return f"{len(results)} benchmarks reproduce their reference values"


def _pentagon_form() -> str:
    from amplituhedron.forms.polytope import canonical_function

    value = canonical_function((15, 40, 130), [[1, t, t * t] for t in range(5)])
    assert value == _PENTAGON, f"the pentagon canonical function is {value}, expected {_PENTAGON}"
    return f"the pentagon canonical function equals {_PENTAGON}"


def _optional_packages() -> str:
    found = {name: importlib.util.find_spec(name) is not None for name in _OPTIONAL_PACKAGES}
    return ", ".join(f"{name} {'found' if present else 'not installed'}" for name, present in found.items())


def _assistant_provider() -> str:
    from amplituhedron.ai.config import describe, load_ai_config

    settings = describe(load_ai_config())
    if settings["provider"] == "mock":
        return "provider mock (no API key set; the assistant answers offline)"
    variable = settings["key_variable"]
    key = f"; key variable {variable} is {'set' if settings['key_set'] else 'not set'}" if variable else ""
    return f"provider {settings['provider']}, model {settings['model']}{key}"


_CHECKS: tuple[tuple[str, Callable[[], str]], ...] = (
    ("sub-packages", _subpackages),
    ("feature registry", _feature_registry),
    ("cell count", _cell_count),
    ("benchmarks", _benchmarks),
    ("pentagon form", _pentagon_form),
    ("optional packages", _optional_packages),
    ("assistant provider", _assistant_provider),
)


def _live_items() -> list[dict[str, Any]]:
    """The steps of the live assistant check as items named ``live: <step>``."""
    from amplituhedron.ai.live_check import run_live_check

    return [
        {
            "name": f"live: {result.name}",
            "passed": result.passed,
            "detail": result.detail,
            "seconds": result.seconds,
        }
        for result in run_live_check()
    ]


@command
def run(args: argparse.Namespace) -> int:
    """Run the self-test, and the live check with ``--live``; return 0 only when everything passed."""
    items = [_item(name, check) for name, check in _CHECKS]
    lines = [_line(item) for item in items]
    if args.live:
        live = _live_items()
        items += live
        lines += [_line(item) for item in live]
        lines.append("LIVE CHECK PASSED" if all(item["passed"] for item in live) else "LIVE CHECK FAILED")
    passed = all(item["passed"] for item in items)
    lines.append("SELF-TEST PASSED" if passed else "SELF-TEST FAILED")
    emit(args, {"passed": passed, "items": items}, lines)
    return EXIT_OK if passed else EXIT_CHECK_FAILED


def _line(item: dict[str, Any]) -> str:
    return f"{'PASS' if item['passed'] else 'FAIL'} {item['name']}: {item['detail']}"
