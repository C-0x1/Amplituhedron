from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.integrals.symbols import (
    Symbol,
    alphabet,
    clip_last,
    expand_letters,
    is_integrable,
    shuffle,
    symbol_li,
    symbol_log,
    symbol_of_rogers_five_term,
    symbol_product,
)

x, y = sympy.symbols("x y")


def test_symbols_of_classical_polylogarithms():
    assert symbol_li(2, x) == -Symbol({(1 - x, x): 1}) and symbol_li(2, x).weight == 2
    assert symbol_li(1, x) == -symbol_log(1 - x) and symbol_li(3, x).terms == {(1 - x, x, x): -1}
    assert repr(symbol_li(2, x)) == "Symbol(-1 [1 - x | x])" and repr(Symbol()) == "Symbol(0)"
    with pytest.raises(ValidationError):
        symbol_li(0, x)


def test_arithmetic():
    a, b = symbol_log(x), symbol_log(y)
    assert (a + b) - b == a and 2 * a == a + a and (a - a) == 0 and (a - a).is_zero()
    assert (a + symbol_li(2, x)).weight is None and Symbol().weight is None
    assert Symbol({(x,): Fraction(1, 2), (y,): 0}).terms == {(x,): Fraction(1, 2)}
    assert a != b and a.__eq__("text") is NotImplemented
    with pytest.raises(TypeError):
        hash(a)


def test_multiplicativity():
    assert expand_letters(symbol_log(x * y)) == symbol_log(x) + symbol_log(y)
    assert expand_letters(symbol_log(x**3 / y)) == 3 * symbol_log(x) - symbol_log(y)
    assert expand_letters(symbol_log(-2 * x)) == symbol_log(x) and expand_letters(symbol_log(5)).is_zero()
    assert expand_letters(symbol_log(1 - x)) == symbol_log(x - 1)
    assert expand_letters(symbol_log(1 - x**2)) == symbol_log(x - 1) + symbol_log(x + 1)


def test_five_term_relation_has_zero_symbol():
    raw = symbol_of_rogers_five_term()
    assert not raw.is_zero() and expand_letters(raw).is_zero() and is_integrable(raw)
    inversion = (
        symbol_li(2, x) + symbol_li(2, 1 / x) + symbol_product(symbol_log(x), symbol_log(x)) * Fraction(1, 2)
    )
    assert expand_letters(inversion).is_zero()


def test_shuffle_product():
    assert len(shuffle((x,), (y,)).terms) == 2 and shuffle((x,), (x,)) == Symbol({(x, x): 2})
    assert len(shuffle((x, y), (x + 1,)).terms) == 3 and shuffle((), (x,)) == symbol_log(x)
    product = symbol_product(symbol_log(x), symbol_log(y))
    assert product == Symbol({(x, y): 1, (y, x): 1})
    assert symbol_product(symbol_log(x) * 2, symbol_li(2, y)).weight == 3


def test_integrability():
    assert is_integrable(symbol_li(2, x)) and is_integrable(symbol_li(3, x)) and is_integrable(Symbol())
    assert not is_integrable(Symbol({(x, y): 1}))
    assert is_integrable(symbol_product(symbol_log(x), symbol_log(y)))
    assert is_integrable(symbol_li(2, x * y)) and not is_integrable(Symbol({(1 - x * y, x): 1}))
    assert is_integrable(symbol_product(symbol_li(2, x), symbol_log(y)))
    assert not is_integrable(Symbol({(x, x, y): 1}))
    with pytest.raises(ValidationError):
        is_integrable(symbol_log(x) + Symbol({(x, y): 1}))


def test_alphabet_and_derivative():
    sym = expand_letters(symbol_li(2, x * y))
    assert alphabet(sym) == [x, x * y - 1, y]
    last = clip_last(symbol_li(3, x))
    assert list(last) == [x] and last[x] == symbol_li(2, x)
    parts = clip_last(symbol_product(symbol_log(x), symbol_log(y)))
    assert parts[x] == symbol_log(y) and parts[y] == symbol_log(x)
    with pytest.raises(ValidationError):
        clip_last(Symbol({(): 1}))
