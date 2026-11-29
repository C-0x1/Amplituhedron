"""Ask the laboratory a question: an agent that may call every registered tool and whose answer is graded.

:func:`ask` offers the model every tool of :mod:`amplituhedron.ai.toolkit`. The model can compute exact
values of matrices, cells, polytopes and amplitudes, and every computation is recorded as evidence. The
final answer is then graded by the guardrails: a number that no computation supports keeps the answer at
the label ``unverified``, and an answer whose numbers all come from computations is
``verified-by-computation``.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client, tool_call_reply
>>> client = mock_client([tool_call_reply("count_cells", {"k": 2, "n": 4}), "Gr(2, 4) has 33 cells."])
>>> result = ask_laboratory("How many positroid cells does Gr(2, 4) have?", client=client)
>>> result.label.value, result.feature
('verified-by-computation', 'AI21')
"""

from __future__ import annotations

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.ai.toolkit import tool_specs
from amplituhedron.core.errors import ValidationError

__all__ = ["ASK_PROMPT", "ask_laboratory"]
__features__ = ("AI21",)

ASK_PROMPT = register_prompt(
    PromptTemplate(
        "ask-laboratory",
        "1",
        "Answer the question below. Call a laboratory tool for every number and every fact about a "
        "matrix, a positroid cell, a polytope or an amplitude, because the tools compute exact values. Say "
        "which tool gave each number. If no tool can answer, say so.\n\nQuestion: {{question}}",
    )
)
"""The prompt template of :func:`ask_laboratory`."""

_FEATURE = "AI21"


def ask_laboratory(question: str, client: SupportsComplete | None = None, max_steps: int = 8) -> AIResult:
    """Answer a question with every registered laboratory tool available to the model.

    Parameters
    ----------
    question
        The question in plain words, for example ``"How many cells does Gr(2, 5) have?"``.
    client
        The chat client. ``None`` uses the configured client, which is an offline mock without a key.
    max_steps
        The largest number of model requests of the agent loop.

    Returns
    -------
    AIResult
        The answer, graded against the results of the tool calls it made.

    Raises
    ------
    ValidationError
        If the question is empty.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValidationError("ask_laboratory needs a question in words")
    return run_copilot(
        _FEATURE,
        ASK_PROMPT.name,
        {"question": question.strip()},
        client=client,
        tools=tool_specs(),
        max_steps=max_steps,
    )
