"""JSON serialisation of mathematical objects with exact round trips.

Fractions, tuples, sets, numpy arrays, sympy expressions, multi-precision numbers and the
laboratory's dataclasses are encoded with tagged dictionaries such as ``{"$frac": "3/7"}``.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError

__all__ = ["dumps", "from_jsonable", "load_json", "loads", "save_json", "to_jsonable"]
__features__ = ("R55",)


def to_jsonable(obj: Any) -> Any:
    """Convert an object to JSON-compatible data.

    Examples
    --------
    >>> from fractions import Fraction
    >>> to_jsonable((Fraction(3, 7), 2))
    {'$tuple': [{'$frac': '3/7'}, 2]}
    """
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Fraction):
        return {"$frac": f"{obj.numerator}/{obj.denominator}"}
    if isinstance(obj, complex):
        return {"$complex": [obj.real, obj.imag]}
    if isinstance(obj, np.ndarray):
        return {"$ndarray": obj.tolist(), "dtype": str(obj.dtype)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, tuple):
        return {"$tuple": [to_jsonable(x) for x in obj]}
    if isinstance(obj, set | frozenset):
        items = [to_jsonable(x) for x in obj]
        return {"$set": sorted(items, key=lambda x: json.dumps(x, sort_keys=True))}
    if isinstance(obj, list):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            return {k: to_jsonable(v) for k, v in obj.items()}
        return {"$dict": [[to_jsonable(k), to_jsonable(v)] for k, v in obj.items()]}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        cls = type(obj)
        data = {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        return {"$dataclass": f"{cls.__module__}:{cls.__qualname__}", "fields": data}
    module = type(obj).__module__
    if module.startswith("sympy"):
        import sympy

        return {"$sympy": sympy.srepr(obj)}
    if module.startswith("mpmath"):
        return {"$mpf": str(obj)}
    raise ValidationError(f"cannot serialise object of type {type(obj).__name__}")


def _hashable(x: Any) -> Any:
    return tuple(_hashable(y) for y in x) if isinstance(x, list) else x


def from_jsonable(data: Any) -> Any:
    """Invert :func:`to_jsonable`.

    Dataclasses are re-created only from modules of this package; any other class name raises
    :class:`~amplituhedron.core.errors.ValidationError`.
    """
    if isinstance(data, list):
        return [from_jsonable(x) for x in data]
    if not isinstance(data, dict):
        return data
    if "$frac" in data:
        return Fraction(data["$frac"])
    if "$complex" in data:
        return complex(*data["$complex"])
    if "$ndarray" in data:
        return np.array(data["$ndarray"], dtype=data.get("dtype"))
    if "$tuple" in data:
        return tuple(from_jsonable(x) for x in data["$tuple"])
    if "$set" in data:
        return frozenset(_hashable(from_jsonable(x)) for x in data["$set"])
    if "$dict" in data:
        return {_hashable(from_jsonable(k)): from_jsonable(v) for k, v in data["$dict"]}
    if "$sympy" in data:
        import sympy

        return sympy.sympify(data["$sympy"])
    if "$mpf" in data:
        import mpmath

        return mpmath.mpf(data["$mpf"])
    if "$dataclass" in data:
        module_name, _, qualname = data["$dataclass"].partition(":")
        if not (module_name == "amplituhedron" or module_name.startswith("amplituhedron.")):
            raise ValidationError(f"refusing to load dataclass from module {module_name!r}")
        target: Any = importlib.import_module(module_name)
        for part in qualname.split("."):
            target = getattr(target, part)
        return target(**{k: from_jsonable(v) for k, v in data["fields"].items()})
    return {k: from_jsonable(v) for k, v in data.items()}


def dumps(obj: Any, indent: int | None = None) -> str:
    """Serialise to a JSON string."""
    return json.dumps(to_jsonable(obj), indent=indent)


def loads(text: str) -> Any:
    """Deserialise from a JSON string.

    Examples
    --------
    >>> from fractions import Fraction
    >>> loads(dumps({(1, 2): Fraction(1, 2)}))
    {(1, 2): Fraction(1, 2)}
    """
    return from_jsonable(json.loads(text))


def save_json(obj: Any, path: str | Path) -> None:
    """Write an object to a JSON file."""
    Path(path).write_text(dumps(obj, indent=1), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    """Read an object from a JSON file."""
    return loads(Path(path).read_text(encoding="utf-8"))
