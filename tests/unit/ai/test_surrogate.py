"""Membership surrogate: accuracy on the (5,1,2) problem and the exact fallback."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import amplituhedron.ai.surrogate as surrogate_module
from amplituhedron.ai.surrogate import (
    FALLBACK_CONFIDENCE,
    SurrogateModel,
    membership_features,
    train_membership_surrogate,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.tree.membership import in_interior

MOMENT_CURVE_5_1_2 = [[1, t, t * t] for t in range(1, 6)]


@pytest.fixture(scope="module")
def model() -> SurrogateModel:
    return train_membership_surrogate((5, 1, 2), MOMENT_CURVE_5_1_2, 400, seed=0)


def _points(seed: int, count: int) -> list[list[list[Fraction]]]:
    """Seeded points ``Y`` of the (5,1,2) problem, on a dyadic grid."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        x = Fraction(int(rng.integers(-64, 6 * 64)), 64)
        y = Fraction(int(rng.integers(-64, 26 * 64)), 64)
        out.append([[Fraction(1), x, y]])
    return out


def test_the_surrogate_reaches_at_least_90_percent_accuracy_on_the_held_out_set(model):
    assert model.report.accuracy >= 0.9
    assert model.report.status is Status.NUMERIC


def test_the_held_out_set_contains_both_classes(model):
    assert 0 < model.report.test_positives < model.report.test_size


def test_training_and_held_out_sizes_add_up_to_the_sample(model):
    assert model.report.train_size + model.report.test_size == 400


def test_predict_with_fallback_always_equals_the_exact_answer(model):
    for Y in _points(seed=11, count=60):
        exact = in_interior(Y, MOMENT_CURVE_5_1_2, 2)
        assert model.predict_with_fallback(Y).value is exact


def test_fallback_answers_are_exact_and_surrogate_answers_are_confident(model):
    for Y in _points(seed=12, count=60):
        result = model.predict_with_fallback(Y)
        if result.status is Status.NUMERIC:
            assert result.provenance.details["confidence"] >= FALLBACK_CONFIDENCE
        else:
            assert result.status is Status.THEOREM


def test_the_model_is_reproducible_for_a_fixed_seed():
    first = train_membership_surrogate((5, 1, 2), MOMENT_CURVE_5_1_2, 60, seed=3)
    second = train_membership_surrogate((5, 1, 2), MOMENT_CURVE_5_1_2, 60, seed=3)
    assert np.array_equal(first.weights, second.weights)
    assert first.bias == second.bias


def test_features_are_invariant_under_rescaling_of_y():
    Y = [[Fraction(1), Fraction(2), Fraction(5)]]
    scaled = [[Fraction(3) * x for x in Y[0]]]
    base = membership_features(Y, MOMENT_CURVE_5_1_2, 2).value
    again = membership_features(scaled, MOMENT_CURVE_5_1_2, 2).value
    assert np.allclose(base, again)


def test_features_have_the_documented_length_and_numeric_status():
    result = membership_features([[1, 2, 5]], MOMENT_CURVE_5_1_2, 2)
    # 5 boundary signs, 5 boundary log-magnitudes, 1 minimum, 4 flip signs, 4 flip log-magnitudes,
    # the flip excess and the count of non-positive boundary brackets.
    assert len(result.value) == 5 + 5 + 1 + 4 + 4 + 2
    assert result.status is Status.NUMERIC


def test_one_class_samples_are_rejected(monkeypatch):
    monkeypatch.setattr(surrogate_module, "in_interior", lambda *args: False)
    with pytest.raises(ValidationError, match="one class"):
        train_membership_surrogate((5, 1, 2), MOMENT_CURVE_5_1_2, 40, seed=0)


def test_wrong_parameter_triples_are_rejected():
    with pytest.raises(ValidationError, match="\\(n, k, m\\)"):
        train_membership_surrogate((5, 1), MOMENT_CURVE_5_1_2, 40)


def test_unsupported_m_is_rejected():
    with pytest.raises(ValidationError, match="m = 1, 2, 4"):
        train_membership_surrogate((5, 1, 3), MOMENT_CURVE_5_1_2, 40)


def test_too_small_n_is_rejected():
    with pytest.raises(ValidationError, match="n >= k \\+ m \\+ 1"):
        train_membership_surrogate((3, 1, 2), [[1, 1, 1], [1, 2, 4], [1, 3, 9]], 40)


def test_data_of_the_wrong_shape_is_rejected():
    with pytest.raises(ValidationError, match="rows of length"):
        train_membership_surrogate((5, 1, 2), [[1, 2]] * 5, 40)


def test_too_few_samples_are_rejected():
    with pytest.raises(ValidationError, match="at least"):
        train_membership_surrogate((5, 1, 2), MOMENT_CURVE_5_1_2, 5)
