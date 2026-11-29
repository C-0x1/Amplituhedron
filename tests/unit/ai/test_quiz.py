"""Quizzes: answer keys come from the laboratory, and the model may only rephrase question text."""

from __future__ import annotations

import pytest

from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.quiz import QUIZ_TOPIC, grade_quiz, make_quiz
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.enumeration import count_cells, f_vector


def test_the_first_question_of_seed_zero_asks_for_the_cells_of_gr_2_4_and_its_key_is_33():
    first = make_quiz(QUIZ_TOPIC, count=3, seed=0)[0]
    assert first["question"] == "How many positroid cells does Gr>=0(2,4) have?"
    assert first["answer"] == 33 == count_cells(2, 4)
    assert first["source"] == "positroids.enumeration.count_cells"


def test_every_answer_key_is_recomputed_by_the_laboratory():
    quiz = make_quiz(QUIZ_TOPIC, count=24, seed=3)
    assert len({question["question"] for question in quiz}) == 24
    for question in quiz:
        k, n = question["k"], question["n"]
        if question["template"] == "cells":
            expected = count_cells(k, n)
        elif question["template"] == "top-dimension":
            expected = k * (n - k)
        else:
            expected = f_vector(k, n)[1]
        assert question["answer"] == expected


def test_a_wrong_model_rephrasing_never_changes_the_answer_key_and_is_rejected():
    wrong = "How many positroid cells does Gr>=0(2,4) have? The answer is 40."
    quiz = make_quiz(QUIZ_TOPIC, count=1, seed=0, client=mock_client([wrong]))
    assert quiz[0]["answer"] == 33
    assert quiz[0]["question"] == "How many positroid cells does Gr>=0(2,4) have?"
    assert quiz[0]["rephrased"] is False


def test_a_rephrasing_that_keeps_every_number_in_order_is_accepted():
    text = "Gr>=0(2,4): how many positroid cells are there?"
    quiz = make_quiz(QUIZ_TOPIC, count=1, seed=0, client=mock_client([text]))
    assert quiz[0]["question"] == text
    assert quiz[0]["rephrased"] is True
    assert quiz[0]["answer"] == 33


def test_bad_arguments_are_refused():
    with pytest.raises(ValidationError):
        make_quiz("sign flips")
    with pytest.raises(ValidationError):
        make_quiz(QUIZ_TOPIC, count=0)
    with pytest.raises(ValidationError):
        make_quiz(QUIZ_TOPIC, count=25)
    with pytest.raises(ValidationError):
        make_quiz(QUIZ_TOPIC, seed=-1)


def test_grading_accepts_answers_by_id_and_counts_the_correct_ones():
    quiz = make_quiz(QUIZ_TOPIC, count=3, seed=0)
    answers = {question["id"]: question["answer"] for question in quiz}
    answers["Q02"] = 999
    result = grade_quiz(quiz, answers)
    assert result["total"] == 3
    assert result["score"] == 2
    assert [item["correct"] for item in result["results"]] == [True, False, True]


def test_grading_accepts_answers_by_position_and_reads_text_numbers():
    quiz = make_quiz(QUIZ_TOPIC, count=3, seed=0)
    result = grade_quiz(quiz, [str(question["answer"]) for question in quiz])
    assert result["score"] == 3


def test_a_non_integer_answer_is_incorrect_and_a_short_list_is_refused():
    quiz = make_quiz(QUIZ_TOPIC, count=2, seed=0)
    result = grade_quiz(quiz, {quiz[0]["id"]: "thirty-three"})
    assert result["results"][0]["correct"] is False
    with pytest.raises(ValidationError):
        grade_quiz(quiz, [1])
