"""Context building: object descriptions, truncation notes, budgets and hashes."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import sympy

from amplituhedron.ai.context import build_context, context_hash, describe_object
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.experiments.runner import ExperimentRunner
from amplituhedron.positroids.affine import AffinePermutation

SMALL = [[1, 0, -1, -2], [0, 1, 3, 4]]


def big_matrix(rows=20, columns=12):
    return [[(i - 3) * (j + 1) for j in range(columns)] for i in range(rows)]


def test_a_small_matrix_is_shown_entry_by_entry():
    text = describe_object(SMALL)
    assert text.splitlines() == [
        "matrix with 2 rows and 4 columns (exact entries)",
        "[1, 0, -1, -2]",
        "[0, 1, 3, 4]",
    ]
    assert "truncated" not in text


def test_fractions_stay_exact_and_floats_are_named_as_such():
    exact = describe_object([[Fraction(1, 2), 3], [0, Fraction(-13, 18000)]])
    assert "(exact entries)" in exact
    assert "[1/2, 3]" in exact and "[0, -13/18000]" in exact
    floating = describe_object(np.array([[0.5, 1.0], [2.25, 1e-9]]))
    assert "(floating-point entries)" in floating
    assert "[0.5, 1]" in floating and "[2.25, 1e-09]" in floating


def test_truncation_note_is_present_for_a_large_matrix():
    text = describe_object(big_matrix())
    lines = text.splitlines()
    assert lines[0] == "matrix with 20 rows and 12 columns (exact entries)"
    assert lines[1] == "minimum -36, maximum 192, 12 zero entries, 36 negative entries"
    assert lines[2] == "top-left block of 3 rows and 6 columns:"
    assert lines[3] == "[-3, -6, -9, -12, -15, -18]"
    assert lines[-1] == "[truncated: 222 of 240 entries are not shown]"


def test_numpy_and_sympy_matrices_and_vectors_are_recognised():
    assert (
        describe_object(np.array(SMALL)).splitlines()[0] == "matrix with 2 rows and 4 columns (exact entries)"
    )
    assert describe_object(sympy.Matrix(SMALL)).splitlines()[1] == "[1, 0, -1, -2]"
    assert describe_object(np.array([1, 2, 3])).splitlines() == [
        "matrix with 1 rows and 3 columns (exact entries)",
        "[1, 2, 3]",
    ]


def test_symbolic_and_complex_matrices_are_labelled():
    a, b = sympy.symbols("a b")
    small = describe_object(sympy.Matrix([[1, a], [b, sympy.Rational(1, 2)]]))
    assert small.splitlines() == ["matrix with 2 rows and 2 columns (symbolic entries)", "[1, a]", "[b, 1/2]"]
    large = describe_object(sympy.Matrix(9, 9, lambda i, j: a + i * j))
    assert "free symbols: a" in large
    assert "[truncated: 63 of 81 entries are not shown]" in large
    assert "(complex entries)" in describe_object(np.array([[1j, 2], [3, 4]]))


def test_a_cell_is_described_by_window_dimension_and_necklace():
    text = describe_object(AffinePermutation((2, 5, 4, 7)))
    assert "Gr(2, 4)" in text
    assert "window values: (2, 5, 4, 7)" in text
    assert "dimension: 2" in text
    assert "Grassmann necklace: (1, 3), (2, 3), (1, 3), (1, 4)" in text


def test_an_expression_is_described_with_its_free_symbols():
    x, y = sympy.symbols("x y")
    assert describe_object(1 / (x * (x + y))) == "expression: 1/(x*(x + y))\nfree symbols: x, y"
    assert describe_object(sympy.Rational(13, 18000)) == "expression: 13/18000\nfree symbols: none"


def test_a_result_is_described_with_status_method_and_value():
    provenance = Provenance(
        Status.THEOREM, "fan triangulation", ("Z is positive",), ("ArkaniHamedBaiLam2017",)
    )
    text = describe_object(Result(Fraction(13, 18000), provenance))
    assert text.splitlines() == [
        "result with status theorem (method: fan triangulation)",
        "assumptions: Z is positive",
        "references: [ArkaniHamedBaiLam2017]",
        "value: 13/18000",
    ]
    bare = describe_object(Result(SMALL, Provenance(Status.EXACT, "product")))
    assert bare.splitlines()[:2] == [
        "result with status exact (method: product)",
        "value: matrix with 2 rows and 4 columns (exact entries)",
    ]


def test_an_experiment_record_is_described():
    with ExperimentRegistry(":memory:") as registry:
        record = ExperimentRunner(ExperimentConfig("census", "cell_census", {"k": 1, "n": 3}), registry).run()
    text = describe_object(record)
    assert text.splitlines()[0] == f"experiment record {record.id}"
    assert "name: census; task: cell_census; status: done" in text
    assert 'parameters: {"k": 1, "n": 3}' in text
    assert '"f_vector": [3, 3, 1]' in text


def test_other_objects_fall_back_to_json_or_repr():
    assert describe_object({"k": 2, "value": Fraction(1, 3), "window": (2, 5)}) == (
        '{"k": 2, "value": "1/3", "window": [2, 5]}'
    )
    assert describe_object("plain text") == "plain text"
    assert describe_object(Fraction(6, 4)) == "3/2"
    assert describe_object(7) == "7"
    assert describe_object([1, 2, 3]) == "[1, 2, 3]"
    assert describe_object([[1, 2], [3]]) == "[[1, 2], [3]]"
    assert describe_object([["a", "b"]]) == '[["a", "b"]]'
    assert describe_object(object()).startswith("<object object at")
    assert describe_object(np.array([])) == "[]"
    assert describe_object({"status": Status.EXACT, "n": np.int64(4), "set": {3, 1}}) == (
        '{"status": "exact", "n": 4, "set": [1, 3]}'
    )
    assert describe_object(Provenance(Status.EXACT, "product")).startswith(
        '{"status": "exact", "method": "product"'
    )


def test_plain_enumerations_are_written_by_value():
    import enum

    class Colour(enum.Enum):
        BLACK = 0
        WHITE = 1

    assert describe_object({"colours": [Colour.BLACK, Colour.WHITE]}) == '{"colours": [0, 1]}'


def test_long_descriptions_are_cut_with_a_note():
    text = describe_object("x" * 5000, max_chars=300)
    assert len(text) <= 300
    assert text.endswith("[truncated: 5000 characters in full, only the first part is shown]")
    assert describe_object("short", max_chars=300) == "short"


def test_build_context_puts_each_object_under_its_heading():
    context = build_context({"matrix C": SMALL, "cell": AffinePermutation((2, 5, 4, 7)), "k": 2})
    assert context.startswith("## matrix C\nmatrix with 2 rows and 4 columns")
    assert "\n\n## cell\npositroid cell" in context
    assert context.endswith("## k\n2")
    assert "Shortened" not in context
    assert build_context({}) == ""


def test_build_context_shortens_the_largest_items_first_and_says_so():
    objects = {"small": "s" * 100, "huge": "h" * 5000, "large": "l" * 3000}
    context = build_context(objects, budget_chars=2000)
    assert len(context) <= 2000
    assert "s" * 100 in context
    assert "h" * 5000 not in context and "l" * 3000 not in context
    assert "[truncated: 5000 characters in full, only the first part is shown]" in context
    assert "[truncated: 3000 characters in full, only the first part is shown]" in context
    assert context.endswith("Shortened to fit the context budget: huge, large")


def test_build_context_only_shortens_what_is_necessary():
    objects = {"a": "a" * 400, "b": "b" * 900}
    context = build_context(objects, budget_chars=1000)
    assert len(context) <= 1000
    assert "a" * 400 in context
    assert context.endswith("Shortened to fit the context budget: b")
    assert context.count("b") > 400


def test_an_impossible_budget_and_wrong_arguments_raise():
    with pytest.raises(ValidationError, match="too small for 3 object"):
        build_context({"a": "a" * 500, "b": "b" * 500, "c": "c" * 500}, budget_chars=200)
    with pytest.raises(ValidationError, match="budget_chars"):
        build_context({"a": 1}, budget_chars=10)
    with pytest.raises(ValidationError, match="max_chars"):
        describe_object(SMALL, max_chars=True)
    with pytest.raises(ValidationError, match="mapping"):
        build_context([("a", 1)])


def test_context_hash_is_stable_and_sensitive():
    context = build_context({"matrix": SMALL})
    assert context_hash(context) == context_hash(build_context({"matrix": SMALL}))
    assert context_hash(context) != context_hash(context + " ")
    assert len(context_hash(context)) == 64
    with pytest.raises(ValidationError):
        context_hash({"matrix": SMALL})
