"""Memoisation in memory and on disk, and content hashes of mathematical data."""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from amplituhedron.core.configuration import get_config

__all__ = ["content_hash", "disk_cache", "memoize"]


def _canonical(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, dict):
        return {
            "$dict": sorted(
                ([_canonical(k), _canonical(v)] for k, v in obj.items()),
                key=lambda kv: json.dumps(kv[0], sort_keys=True),
            )
        }
    if isinstance(obj, set | frozenset):
        return {"$set": sorted((_canonical(x) for x in obj), key=lambda x: json.dumps(x, sort_keys=True))}
    if isinstance(obj, list | tuple):
        return [_canonical(x) for x in obj]
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if hasattr(obj, "tolist"):
        return _canonical(obj.tolist())
    return repr(obj)


def content_hash(obj: Any) -> str:
    """SHA-256 of a canonical JSON rendering (independent of dictionary and set order).

    Examples
    --------
    >>> content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1})
    True
    """
    text = json.dumps(_canonical(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def memoize(maxsize: int | None = 1024) -> Callable[[Callable[..., Any]], Any]:
    """Memoise a function of hashable arguments (wrapper around :func:`functools.lru_cache`).

    The wrapped function exposes ``cache_clear()`` and ``cache_info()``.
    """

    def decorator(fn: Callable[..., Any]) -> Any:
        return functools.lru_cache(maxsize=maxsize)(fn)

    return decorator


def disk_cache(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Cache JSON-serialisable results under ``<data_dir>/cache/<name>/`` keyed by the arguments."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            folder = get_config().data_dir / "cache" / name
            path = folder / f"{content_hash([args, kwargs])}.json"
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
            result = fn(*args, **kwargs)
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result), encoding="utf-8")
            return result

        return wrapper

    return decorator
