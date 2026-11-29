import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.physics.kinematics import random_kinematics
from amplituhedron.physics.simplify import (
    A,
    B,
    S,
    apply_schouten,
    canonicalize_brackets,
    equivalent_on_shell,
    evaluate_on,
    numeric_fingerprint,
    to_latex,
)


def test_canonical_form():
    assert canonicalize_brackets(A(2, 1)) == -A(1, 2) and canonicalize_brackets(B(3, 3)) == 0
    assert canonicalize_brackets(A(2, 1) * B(3, 1) + S(2, 1)) == A(1, 2) * B(1, 3) + S(1, 2)
    assert canonicalize_brackets(A(1, 2) + A(2, 1)) == 0 and canonicalize_brackets(S(3, 1, 2)) == S(1, 2, 3)


def test_on_shell_equivalence():
    conservation = equivalent_on_shell(S(1, 2) + S(1, 3) + S(1, 4), 0, n=4)
    assert conservation.value is True and conservation.status is Status.NUMERIC
    different = equivalent_on_shell(S(1, 2), S(1, 3), n=4)
    assert different.value is False and different.status is Status.EXACT
    assert equivalent_on_shell(S(1, 2), A(1, 2) * B(1, 2), n=5).value
    assert (
        equivalent_on_shell(S(1, 2, 3), S(4, 5), n=5).value
        and not equivalent_on_shell(S(1, 2, 3), S(4, 5), n=6).value
    )
    five = sum(A(1, j) * B(j, 3) for j in range(1, 6))
    assert equivalent_on_shell(five, 0, n=5).value


def test_schouten_rewriting():
    identity = A(1, 2) * A(3, 4) + A(1, 3) * A(4, 2) + A(1, 4) * A(2, 3)
    assert apply_schouten(identity, 1, 2, 3, 4) == 0
    rewritten = apply_schouten(A(2, 1) * A(3, 4) * B(1, 2) + A(1, 2), 1, 2, 3, 4)
    assert rewritten.has(A(1, 3)) and not rewritten.has(A(3, 4))
    kin = random_kinematics(5, 2)
    original = A(2, 1) * A(3, 4) * B(1, 2) + A(1, 2)
    assert evaluate_on(rewritten, kin) == evaluate_on(original, kin)


def test_fingerprints_and_latex():
    values = numeric_fingerprint(A(1, 2) * B(1, 2) - S(1, 2), 5)
    assert values == [0, 0, 0] and len(set(numeric_fingerprint(A(1, 2), 5, seeds=(1, 2)))) == 2
    text = to_latex(A(2, 1) * B(3, 1) / S(3, 1, 2) + A(1, 4) ** 2)
    assert (
        "\\langle 1 2 \\rangle" in text
        and "[1 3]" in text
        and "s_{123}" in text
        and "\\langle 1 4 \\rangle^{2}" in text
    )
    with pytest.raises(ValidationError):
        evaluate_on(sympy.Symbol("q") * A(1, 2), random_kinematics(4, 1))


def test_evaluate_on_keeps_a_large_rational_exact():
    # Regression: sympy.nsimplify rewrites this rational as a product, which is not a Rational.
    big = sympy.Rational(-11958426982419582394129, 228045050615400947712)
    value = evaluate_on(big * A(1, 2) / A(1, 2), random_kinematics(5, seed=1))
    assert (value.numerator, value.denominator) == (int(big.p), int(big.q))
