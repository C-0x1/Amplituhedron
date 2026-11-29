"""``amplituhedron info`` and ``amplituhedron doctor``: versions, optional packages and self-checks.

``info`` reports the library and Python versions, which optional packages are importable, the
data directory, and the AI provider configuration. It names the environment variable that holds
an API key and whether that variable is set, but it never prints a key or part of one.

``doctor`` runs a few checks: the Python version, the core dependencies, a short exact computation,
writability of the data directory, and the AI key status. It exits with 1 if a check fails.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import platform
import sys
from pathlib import Path
from typing import Any

from amplituhedron import __version__
from amplituhedron.cli._parsing import EXIT_CHECK_FAILED, EXIT_OK, add_json, command, emit
from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError

__all__ = ["register", "run"]

_CORE_PACKAGES = ("numpy", "sympy", "networkx", "scipy")
_OPTIONAL_PACKAGES = ("ipywidgets", "sklearn", "pyvista", "plotly", "fastapi", "matplotlib", "gmpy2")


def register(subparsers: Any) -> None:
    """Attach the ``info`` and ``doctor`` commands."""
    info = subparsers.add_parser("info", help="versions, optional packages, data directory and AI settings")
    add_json(info)
    info.set_defaults(func=run, action="info")

    doctor = subparsers.add_parser("doctor", help="self-checks of the installation")
    add_json(doctor)
    doctor.set_defaults(func=run, action="doctor")


def _version(package: str) -> str | None:
    """The installed version of a distribution, or ``None``."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _ai_settings() -> dict[str, Any]:
    """The AI configuration as safe-to-print data, or the reason it cannot be read."""
    from amplituhedron.ai.config import describe, load_ai_config

    try:
        return describe(load_ai_config())
    except ValidationError as exc:
        return {"error": str(exc)}


def _info_payload() -> dict[str, Any]:
    """Everything that ``info`` prints."""
    return {
        "amplituhedron": __version__,
        "python": platform.python_version(),
        "platform": sys.platform,
        "packages": {name: _version(name) for name in _CORE_PACKAGES},
        "optional": {name: importlib.util.find_spec(name) is not None for name in _OPTIONAL_PACKAGES},
        "data_directory": str(get_config().data_dir),
        "ai": _ai_settings(),
    }


def _info_lines(payload: dict[str, Any]) -> list[str]:
    """The text form of ``info``."""
    lines = [
        f"amplituhedron {payload['amplituhedron']} on Python {payload['python']} ({payload['platform']})",
        "core packages: " + ", ".join(f"{k} {v or 'missing'}" for k, v in payload["packages"].items()),
        "optional packages: "
        + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in payload["optional"].items()),
        f"data directory: {payload['data_directory']}",
    ]
    ai = payload["ai"]
    if "error" in ai:
        lines.append(f"AI provider: {ai['error']}")
    else:
        key = (
            f"key in {ai['key_variable']}: {'set' if ai['key_set'] else 'not set'}"
            if ai["key_variable"]
            else ""
        )
        lines.append(f"AI provider: {ai['provider']} (model {ai['model']}); {key}".rstrip("; "))
    return lines


def _nearest_existing(path: Path) -> Path:
    """The path itself or its closest ancestor that exists."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _checks() -> list[dict[str, Any]]:
    """The self-checks of ``doctor``; each has a name, a status and a detail."""
    checks: list[dict[str, Any]] = []

    version_ok = sys.version_info >= (3, 11)
    checks.append(
        {
            "name": "python",
            "status": "ok" if version_ok else "fail",
            "detail": platform.python_version() + ("" if version_ok else " (3.11 or newer is required)"),
        }
    )

    missing = [name for name in _CORE_PACKAGES if _version(name) is None]
    checks.append(
        {
            "name": "core packages",
            "status": "fail" if missing else "ok",
            "detail": "missing: " + ", ".join(missing) if missing else "all present",
        }
    )

    checks.append(_smoke_check())

    data_dir = get_config().data_dir
    writable = os.access(_nearest_existing(data_dir), os.W_OK)
    checks.append(
        {
            "name": "data directory",
            "status": "ok" if writable else "fail",
            "detail": f"{data_dir} {'can be written' if writable else 'is not writable'}",
        }
    )

    ai = _ai_settings()
    if "error" in ai:
        checks.append({"name": "AI settings", "status": "fail", "detail": ai["error"]})
    elif ai["key_required"] and not ai["key_set"]:
        detail = f"no key in {ai['key_variable']}; the offline mock provider is used"
        checks.append({"name": "AI settings", "status": "info", "detail": detail})
    else:
        checks.append({"name": "AI settings", "status": "ok", "detail": f"provider {ai['provider']}"})
    return checks


def _smoke_check() -> dict[str, Any]:
    """A short exact computation: a totally positive point and its membership."""
    from amplituhedron.core.parameters import AmplituhedronParams
    from amplituhedron.sdk.lab import Lab

    try:
        lab = Lab(AmplituhedronParams(5, 2, 2), seed=1)
        C = lab.positive_matrix()
        Z = lab.external_data()
        inside = lab.membership(lab.point(C, Z), Z).inside
        classification = lab.positivity(C).classification
    except Exception as exc:  # the doctor reports any failure of the engines, whatever its type
        return {"name": "exact computation", "status": "fail", "detail": f"{type(exc).__name__}: {exc}"}
    ok = inside and classification == "totally-positive"
    detail = f"{classification}; membership {'inside' if inside else 'outside'}"
    return {"name": "exact computation", "status": "ok" if ok else "fail", "detail": detail}


@command
def run(args: argparse.Namespace) -> int:
    """Print the information, or run the checks, as selected by the command."""
    if args.action == "info":
        payload = _info_payload()
        emit(args, payload, _info_lines(payload))
        return EXIT_OK
    checks = _checks()
    failed = any(check["status"] == "fail" for check in checks)
    lines = [f"[{check['status']}] {check['name']}: {check['detail']}" for check in checks]
    emit(args, {"ok": not failed, "checks": checks}, lines)
    return EXIT_CHECK_FAILED if failed else EXIT_OK
