"""Quiz generation: questions come from templates, and the laboratory computes every answer key.

The answer of each question is computed when the quiz is made: the number of cells of Gr>=0(k, n),
the dimension of its top cell, or the number of its cells of dimension one. With a client, the model
may rephrase a question, but a rephrasing is accepted only when its numbers are exactly the numbers
of the template text, in the same order. The answer key never comes from the model.

Examples
--------
>>> quiz = make_quiz("positroid cells", count=2)
>>> quiz[0]["question"], quiz[0]["answer"]
('How many positroid cells does Gr>=0(2,4) have?', 33)
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import count_cells, f_vector

__all__ = ["QUIZ_REPHRASE_PROMPT", "QUIZ_SIZES", "QUIZ_TOPIC", "grade_quiz", "make_quiz"]
__features__ = ("AI42",)

QUIZ_TOPIC = "positroid cells"
"""The only topic that :func:`make_quiz` knows."""

QUIZ_SIZES: tuple[tuple[int, int], ...] = ((2, 4), (2, 3), (3, 5), (3, 4), (2, 5), (1, 4), (3, 6), (4, 6))
"""The pairs (k, n) that the questions use, in the order in which they are asked."""

_TEMPLATES = ("cells", "top-dimension", "f-vector")

QUIZ_REPHRASE_PROMPT = register_prompt(
    PromptTemplate(
        "quiz-rephrase",
        "1",
        "Rephrase the quiz question below in clearer words. Keep every number exactly as it is, in the same "
        "order, and do not answer the question.\n\nQuestion: {{question}}",
    )
)
"""The prompt template that rephrases a question."""


def make_quiz(
    topic: str,
    count: int = 5,
    seed: int = 0,
    client: SupportsComplete | None = None,
) -> list[dict[str, Any]]:
    """Make a quiz whose answer keys are computed by the laboratory.

    Parameters
    ----------
    topic
        Must be :data:`QUIZ_TOPIC`.
    count
        The number of questions, from 1 to 24.
    seed
        The question with index ``seed`` in the rotation of the question pool comes first, so ``seed=0``
        starts with the number of cells of Gr>=0(2, 4).
    client
        The chat client, used only to rephrase questions. ``None`` keeps the template text.

    Returns
    -------
    list of dict
        One dictionary per question, with the keys ``id``, ``question``, ``answer``, ``topic``, ``template``,
        ``k``, ``n``, ``source`` (the laboratory function that computed the answer) and ``rephrased``.

    Raises
    ------
    ValidationError
        If the topic is unknown, the count is out of range or the seed is negative.
    """
    if not isinstance(topic, str) or topic.strip().lower() != QUIZ_TOPIC:
        raise ValidationError(f"make_quiz knows the topic {QUIZ_TOPIC!r} only")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValidationError("count must be an integer of at least 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValidationError("seed must be a non-negative integer")
    pool = [(template, k, n) for k, n in QUIZ_SIZES for template in _TEMPLATES]
    if count > len(pool):
        raise ValidationError(f"at most {len(pool)} questions are available")
    quiz: list[dict[str, Any]] = []
    for index in range(count):
        template, k, n = pool[(seed + index) % len(pool)]
        text, answer, source = _question(template, k, n)
        rephrased = False
        if client is not None:
            text, rephrased = _rephrase(text, client)
        quiz.append(
            {
                "id": f"Q{index + 1:02d}",
                "question": text,
                "answer": answer,
                "topic": QUIZ_TOPIC,
                "template": template,
                "k": k,
                "n": n,
                "source": source,
                "rephrased": rephrased,
            }
        )
    return quiz


def grade_quiz(
    quiz: Sequence[Mapping[str, Any]],
    answers: Mapping[str, Any] | Sequence[Any],
) -> dict[str, Any]:
    """Grade answers against the answer keys of a quiz.

    Parameters
    ----------
    quiz
        The questions returned by :func:`make_quiz`.
    answers
        A mapping from question id to answer, or a sequence with one answer per question in order. An answer
        is correct when it is the integer of the answer key; text such as ``"33"`` is read as an integer.

    Returns
    -------
    dict
        ``score``, ``total`` and ``results``: for each question its id, whether it is correct, the expected
        answer and the answer given.

    Raises
    ------
    ValidationError
        If a sequence of answers does not have one entry per question.
    """
    if isinstance(answers, Mapping):
        given = dict(answers)
    else:
        if len(answers) != len(quiz):
            raise ValidationError("one answer is needed for each question")
        given = {question["id"]: answer for question, answer in zip(quiz, answers, strict=True)}
    results: list[dict[str, Any]] = []
    for question in quiz:
        raw = given.get(question["id"])
        correct = _as_int(raw) == question["answer"]
        results.append(
            {"id": question["id"], "correct": correct, "expected": question["answer"], "given": raw}
        )
    score = sum(1 for result in results if result["correct"])
    return {"score": score, "total": len(quiz), "results": results}


def _question(template: str, k: int, n: int) -> tuple[str, int, str]:
    if template == "cells":
        return (
            f"How many positroid cells does Gr>=0({k},{n}) have?",
            count_cells(k, n),
            "positroids.enumeration.count_cells",
        )
    if template == "top-dimension":
        return (
            f"What is the dimension of the top cell of Gr>=0({k},{n})?",
            AffinePermutation.top_cell(k, n).dimension(),
            "positroids.affine.AffinePermutation.dimension",
        )
    return (
        f"How many cells of dimension 1 does Gr>=0({k},{n}) have?",
        f_vector(k, n)[1],
        "positroids.enumeration.f_vector",
    )


def _rephrase(text: str, client: SupportsComplete) -> tuple[str, bool]:
    reply = run_copilot("AI42", QUIZ_REPHRASE_PROMPT.name, {"question": text}, client=client)
    candidate = " ".join(reply.text.split())
    if candidate and re.findall(r"\d+", candidate) == re.findall(r"\d+", text):
        return candidate, True
    return text, False


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None
