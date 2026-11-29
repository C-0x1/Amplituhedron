"""Global configuration: precision, tolerance, seed, static rendering and data directory."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from amplituhedron.core.errors import ValidationError

__all__ = ["Config", "get_config", "load_config", "override", "reset_config", "save_config", "set_config"]


@dataclass
class Config:
    """Settings shared by all engines.

    Parameters
    ----------
    precision_digits
        Default working precision (decimal digits) of multi-precision computations.
    tolerance
        Default tolerance of floating-point comparisons.
    seed
        Default random seed.
    static
        Render static figures instead of interactive ones.
    max_cells
        Safety limit on enumerations.
    data_dir
        Directory for caches and the experiment registry.
    """

    precision_digits: int = 50
    tolerance: float = 1e-9
    seed: int = 12345
    static: bool = False
    max_cells: int = 200000
    data_dir: Path = field(default_factory=lambda: Path.home() / ".amplituhedron")


_ENV = {
    "AMPLITUHEDRON_PRECISION": ("precision_digits", int),
    "AMPLITUHEDRON_SEED": ("seed", int),
    "AMPLITUHEDRON_TOLERANCE": ("tolerance", float),
}
_current: Config | None = None


def _from_environment() -> Config:
    config = Config(static=os.environ.get("AMPLITUHEDRON_STATIC") == "1")
    for variable, (name, cast) in _ENV.items():
        if variable in os.environ:
            setattr(config, name, cast(os.environ[variable]))
    return config


def get_config() -> Config:
    """Return the active configuration (created from the environment on first use)."""
    global _current
    if _current is None:
        _current = _from_environment()
    return _current


def reset_config() -> Config:
    """Discard all changes and rebuild the configuration from the environment."""
    global _current
    _current = _from_environment()
    return _current


def _check(values: dict[str, Any]) -> None:
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValidationError(f"unknown configuration key(s): {', '.join(unknown)}")


def set_config(**values: Any) -> Config:
    """Change configuration values.

    Raises
    ------
    ValidationError
        For unknown keys.
    """
    _check(values)
    config = get_config()
    for name, value in values.items():
        setattr(config, name, Path(value) if name == "data_dir" else value)
    return config


@contextmanager
def override(**values: Any) -> Iterator[Config]:
    """Temporarily change configuration values.

    Examples
    --------
    >>> before = get_config().tolerance
    >>> with override(tolerance=1e-3) as cfg:
    ...     cfg.tolerance
    0.001
    >>> get_config().tolerance == before
    True
    """
    _check(values)
    config = get_config()
    saved = {name: getattr(config, name) for name in values}
    set_config(**values)
    try:
        yield config
    finally:
        for name, value in saved.items():
            setattr(config, name, value)


def save_config(path: str | Path) -> None:
    """Write the active configuration to a JSON file."""
    data = asdict(get_config())
    data["data_dir"] = str(data["data_dir"])
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_config(path: str | Path) -> Config:
    """Read configuration values from a JSON file and apply them."""
    return set_config(**json.loads(Path(path).read_text(encoding="utf-8")))
