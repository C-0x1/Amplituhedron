"""LaTeX export: matrices, subsets, affine permutations, brackets, expressions, tables and balance checks."""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.interop.latex import (
    affine_to_latex,
    balanced,
    bracket_to_latex,
    expr_to_latex,
    latex_document,
    matrix_to_latex,
    subset_to_latex,
    table_to_latex,
)
from amplituhedron.positroids.enumeration import enumerate_cells


def test_matrix_to_latex_is_balanced_and_uses_pmatrix():
    text = matrix_to_latex([[Fraction(1, 2), 0], [0, 1]])
    assert "pmatrix" in text
    assert balanced(text)
    assert r"\frac{1}{2} & 0" in text


def test_negative_fractions_put_the_sign_outside_the_fraction():
    assert r"-\frac{3}{4}" in matrix_to_latex([[Fraction(-3, 4)]])


def test_matrix_inputs_are_checked():
    with pytest.raises(ValidationError):
        matrix_to_latex([])
    with pytest.raises(ValidationError):
        matrix_to_latex([[1, 2], [3]])
    with pytest.raises(ValidationError):
        matrix_to_latex([[True]])
    with pytest.raises(ValidationError):
        matrix_to_latex([["a"]])


def test_subset_and_bracket_forms():
    assert subset_to_latex((1, 3)) == r"\{1, 3\}"
    assert bracket_to_latex([1, 2, 3]) == r"\langle Y\, 1 2 3\rangle"
    assert bracket_to_latex(["a", "b"], with_Y=False) == r"\langle a b\rangle"
    assert balanced(subset_to_latex((2,)))
    with pytest.raises(ValidationError):
        bracket_to_latex([])


def test_bracket_labels_are_escaped():
    assert r"\_" in bracket_to_latex(["x_1"], with_Y=False)


def test_affine_permutation_as_latex_window():
    cell = enumerate_cells(2, 4)[0]
    text = affine_to_latex(cell)
    assert text.startswith("f = ")
    assert ", ".join(str(v) for v in cell.values) in text
    assert affine_to_latex((3, 4, 5, 6)) == r"f = \bigl(3, 4, 5, 6\bigr)"
    with pytest.raises(ValidationError):
        affine_to_latex(())


def test_expr_to_latex_uses_sympy_for_expressions_and_numbers():
    x = sympy.Symbol("x")
    assert expr_to_latex(x**2 + 1) == sympy.latex(x**2 + 1)
    assert expr_to_latex(Fraction(1, 3)) == r"\frac{1}{3}"
    assert expr_to_latex(2.5) == "2.5"
    with pytest.raises(ValidationError):
        expr_to_latex("x**2")
    with pytest.raises(ValidationError):
        expr_to_latex(True)


def test_table_is_booktabs_with_escaped_cells():
    text = table_to_latex([["cell", "count"], ["Gr_1", 3]])
    assert r"\toprule" in text and r"\midrule" in text and r"\bottomrule" in text
    assert r"Gr\_1 & 3" in text
    assert balanced(text)
    with pytest.raises(ValidationError):
        table_to_latex([])
    with pytest.raises(ValidationError):
        table_to_latex([["a", "b"], ["c"]])


def test_document_wraps_body_and_escapes_title():
    document = latex_document(matrix_to_latex([[1]]), "Cells & Signs")
    assert r"\title{Cells \& Signs}" in document
    assert r"\begin{document}" in document and r"\end{document}" in document
    assert balanced(document)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"\{ a \}", True),
        (r"a \\ b", True),
        (r"\begin{itemize} \item x \end{itemize}", True),
        (r"\begin{itemize} \item x", False),
        (r"\begin{itemize} \end{enumerate}", False),
        (r"{ a", False),
        (r"a }", False),
        ("", True),
    ],
)
def test_balanced_checks_braces_and_environments(text, expected):
    assert balanced(text) is expected
