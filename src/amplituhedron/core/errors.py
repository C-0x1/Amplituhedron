"""Exception hierarchy shared by every engine of the laboratory."""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = [
    "AmplituhedronError",
    "DegeneracyError",
    "DimensionError",
    "OptionalDependencyError",
    "PositivityError",
    "PrecisionError",
    "ValidationError",
    "require",
]


class AmplituhedronError(Exception):
    """Base class of every error raised by the laboratory."""


class ValidationError(AmplituhedronError, ValueError):
    """An input does not satisfy the documented assumptions."""


class DimensionError(ValidationError):
    """A matrix or vector has the wrong shape."""


class PositivityError(ValidationError):
    """A positivity assumption (on minors or external data) is violated."""


class DegeneracyError(AmplituhedronError):
    """A configuration is degenerate (rank deficient, singular, on a spurious pole)."""


class PrecisionError(AmplituhedronError):
    """The requested numerical accuracy could not be reached."""


class OptionalDependencyError(AmplituhedronError, ImportError):
    """An optional dependency is needed for this feature but is not installed."""


def require(module: str, extra: str) -> ModuleType:
    """Import an optional dependency or explain which extra provides it.

    Parameters
    ----------
    module
        Importable module name, for example ``"jax"``.
    extra
        Name of the optional-dependency group that installs it.

    Returns
    -------
    ModuleType
        The imported module.

    Raises
    ------
    OptionalDependencyError
        If the module cannot be imported.

    Examples
    --------
    >>> require("math", "none").sqrt(4.0)
    2.0
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise OptionalDependencyError(
            f"{module!r} is required for this feature; install it with: pip install 'amplituhedron[{extra}]'"
        ) from exc
