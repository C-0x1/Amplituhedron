"""Reproducible random number generation, including exact random rationals."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from amplituhedron.core.configuration import get_config
from amplituhedron.core.types import ExactMatrix

__all__ = ["make_rng", "random_fraction_matrix", "random_positive_fraction", "spawn_seeds"]
__features__ = ("R38",)


def make_rng(seed: int | None = None) -> np.random.Generator:
    """Return a numpy generator seeded with ``seed`` (default: the configured seed)."""
    return np.random.default_rng(get_config().seed if seed is None else seed)


def spawn_seeds(seed: int, count: int) -> list[int]:
    """Derive ``count`` independent child seeds deterministically.

    Examples
    --------
    >>> spawn_seeds(1, 3) == spawn_seeds(1, 3)
    True
    """
    children = np.random.SeedSequence(seed).spawn(count)
    return [int(child.generate_state(1, dtype=np.uint64)[0]) for child in children]


def random_positive_fraction(rng: np.random.Generator, max_num: int = 9, max_den: int = 9) -> Fraction:
    """A random positive rational with numerator and denominator in the given ranges."""
    return Fraction(int(rng.integers(1, max_num + 1)), int(rng.integers(1, max_den + 1)))


def random_fraction_matrix(
    rng: np.random.Generator, rows: int, cols: int, low: int = -9, high: int = 9
) -> ExactMatrix:
    """A random exact matrix with integer entries in ``[low, high]``."""
    return [[Fraction(int(rng.integers(low, high + 1))) for _ in range(cols)] for _ in range(rows)]
