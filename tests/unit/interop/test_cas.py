"""Computer-algebra export: Mathematica, Macaulay2 and Sage text, sympy round trips and cell exports."""

from __future__ import annotations

import re
from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.interop.cas import (
    export_cells,
    mathematica_roundtrip,
    to_macaulay2,
    to_mathematica,
    to_sage,
)
from amplituhedron.positroids.enumeration import enumerate_cells

HALF = [[Fraction(1, 2), 0], [0, 1]]
x, y = sympy.symbols("x y")


def test_mathematica_matrix_uses_slash_fractions():
    assert to_mathematica(HALF) == "{{1/2, 0}, {0, 1}}"


def test_macaulay2_matrix_starts_with_matrix_brace():
    assert to_macaulay2(HALF).startswith("matrix {{")
    assert to_macaulay2(HALF) == "matrix {{1/2, 0}, {0, 1}}"


def test_sage_matrix_wraps_the_rational_ring():
    assert to_sage(HALF) == "Matrix(QQ, [[1/2, 0], [0, 1]])"


def test_subsets_and_permutations_are_plain_lists():
    assert to_mathematica((1, 3)) == "{1, 3}"
    assert to_sage((3, 4, 5, 6)) == "[3, 4, 5, 6]"
    cell = enumerate_cells(2, 4)[0]
    assert to_mathematica(cell) == "{3, 4, 5, 6}"
    assert to_macaulay2(cell) == "{3, 4, 5, 6}"


def test_polynomial_lists_become_ideals():
    assert to_macaulay2([x**2 + 1, x * y]) == "ideal(x^2 + 1, x*y)"
    assert to_sage([x**2 + 1]) == "ideal([x**2 + 1])"


def test_mathematica_roundtrip_returns_the_same_expression():
    expression = x**2 + 1
    assert mathematica_roundtrip(expression) == expression


def test_roundtrip_refuses_non_sympy_input():
    with pytest.raises(ValidationError):
        mathematica_roundtrip("x**2 + 1")


@pytest.mark.parametrize(
    ("system", "pattern"),
    [
        ("mathematica", r"\{(\d+, )+\d+\}"),
        ("macaulay2", r"\{(\d+, )+\d+\}"),
        ("sage", r"\[(\d+, )+\d+\]"),
    ],
)
def test_export_cells_writes_every_cell_with_a_header(tmp_path, system, pattern):
    target = export_cells(2, 4, system, tmp_path / system / "cells.txt")
    text = target.read_text(encoding="utf-8")
    assert "Amplituhedron export" in text
    assert "cells = " in text
    body = text.split("cells = ", 1)[1]
    assert len(re.findall(pattern, body)) == len(enumerate_cells(2, 4)) == 33


def test_mathematica_export_ends_with_a_semicolon(tmp_path):
    text = export_cells(2, 4, "mathematica", tmp_path / "c.m").read_text(encoding="utf-8")
    assert text.rstrip().endswith("};")


def test_unsupported_objects_and_systems_are_refused(tmp_path):
    with pytest.raises(ValidationError):
        to_mathematica(object())
    with pytest.raises(ValidationError):
        to_sage(True)
    with pytest.raises(ValidationError):
        to_sage([[1, 2], [3]])
    with pytest.raises(ValidationError):
        export_cells(2, 4, "maple", tmp_path / "x.txt")
