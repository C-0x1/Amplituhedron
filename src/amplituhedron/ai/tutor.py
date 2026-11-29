"""Teaching: explanations from the library's definitions, and a Socratic session with four fixed stages.

explain_concept starts from explain_topic, so the definition, its source and its references are the
library's own. Without a model client the explanation is that definition with its references,
labelled CITED. With a client, the model rephrases the definition for the chosen level and may cite
only the references of the topic. SocraticSession moves through four fixed stages: definition,
example, property and edge case. The model is used only to phrase feedback on each answer.

Examples
--------
>>> session = SocraticSession("positroid cell")
>>> session.stage
'definition'
>>> session.next("A cell of the positive Grassmannian.").stage
'definition'
>>> session.stage
'example'
"""

from __future__ import annotations

from dataclasses import dataclass

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.research.explain import explain_topic

__all__ = [
    "EXPLAIN_PROMPT",
    "LEVELS",
    "SOCRATIC_FEEDBACK_PROMPT",
    "STAGES",
    "SocraticSession",
    "SocraticTurn",
    "explain_concept",
]
__features__ = ("AI41", "AI43")

LEVELS: tuple[str, ...] = ("undergraduate", "graduate", "expert")
"""The reader levels that :func:`explain_concept` accepts."""

STAGES: tuple[str, ...] = ("definition", "example", "property", "edge case")
"""The four stages of a Socratic session, in order."""

_QUESTIONS = {
    "definition": "What is {topic}? Give a definition in your own words.",
    "example": "Give one concrete example of {topic}.",
    "property": "Which property of {topic} holds in every case, and why?",
    "edge case": "Where does {topic} stop applying, or which case is special?",
}

EXPLAIN_PROMPT = register_prompt(
    PromptTemplate(
        "explain-concept",
        "1",
        "Explain the concept below for an {{level}} reader in one short paragraph. Use the definition as the "
        "only source of content, and do not add numbers.\n\nConcept: {{topic}}\nDefinition: {{definition}}",
    )
)
"""The prompt template of :func:`explain_concept`."""

SOCRATIC_FEEDBACK_PROMPT = register_prompt(
    PromptTemplate(
        "socratic-feedback",
        "1",
        "A student answered a question in the {{stage}} stage about {{topic}}. Reply with two sentences of "
        "feedback: say what is right and what to think about next. Do not give the full answer.\n\n"
        "Question: {{question}}\nAnswer: {{answer}}",
    )
)
"""The prompt template of the feedback given in a Socratic session."""


@dataclass(frozen=True)
class SocraticTurn:
    """The result of answering one stage.

    Parameters
    ----------
    stage
        The stage that the answer belonged to.
    feedback
        The feedback on the answer.
    question
        The question of the next stage, or ``None`` when the session is finished.
    done
        Whether every stage has been answered.
    """

    stage: str
    feedback: str
    question: str | None
    done: bool


def explain_concept(
    topic: str,
    level: str = "undergraduate",
    client: SupportsComplete | None = None,
) -> AIResult:
    """Explain a topic from the library's definitions, for a reader at the given level.

    Parameters
    ----------
    topic
        A topic of :func:`~amplituhedron.research.explain.list_topics`; matching ignores case and hyphens.
    level
        ``"undergraduate"``, ``"graduate"`` or ``"expert"``.
    client
        The chat client. ``None`` returns the definition itself and makes no model call.

    Raises
    ------
    ValidationError
        If the level or the topic is unknown.
    """
    if level not in LEVELS:
        raise ValidationError(f"level must be one of {LEVELS}, got {level!r}")
    explanation = explain_topic(topic)
    references = list(explanation.references)
    if client is None:
        text = explanation.definition
        if references:
            text += "\n\nReferences: " + "; ".join(explanation.formatted_references())
        label = Label.CITED if references else Label.UNVERIFIED
        return AIResult(text=text, label=label, citations=references, feature="AI41")
    return run_copilot(
        "AI41",
        EXPLAIN_PROMPT.name,
        {"level": level, "topic": explanation.topic, "definition": explanation.definition},
        client=client,
        citations_from=references,
    )


class SocraticSession:
    """A session that asks one question per stage, in the order of :data:`STAGES`.

    Parameters
    ----------
    topic
        The concept that the questions are about.
    client
        The chat client, used only to phrase feedback. ``None`` gives fixed feedback and makes no model call.

    Raises
    ------
    ValidationError
        If the topic is empty.
    """

    def __init__(self, topic: str, client: SupportsComplete | None = None) -> None:
        if not isinstance(topic, str) or not topic.strip():
            raise ValidationError("a Socratic session needs a topic")
        self.topic = topic.strip()
        self.client = client
        self.answers: list[str] = []
        self._index = 0

    @property
    def stage(self) -> str | None:
        """The current stage, or ``None`` when the session is finished."""
        return STAGES[self._index] if self._index < len(STAGES) else None

    @property
    def done(self) -> bool:
        """Whether every stage has been answered."""
        return self._index >= len(STAGES)

    def question(self) -> str | None:
        """The question of the current stage, or ``None`` when the session is finished."""
        stage = self.stage
        return None if stage is None else _QUESTIONS[stage].format(topic=self.topic)

    def next(self, answer: str) -> SocraticTurn:
        """Answer the current stage and move to the next one.

        Raises
        ------
        ValidationError
            If the session is finished or the answer is empty.
        """
        if self.done:
            raise ValidationError("the session is finished; every stage has been answered")
        if not isinstance(answer, str) or not answer.strip():
            raise ValidationError("an answer is needed; a rough answer is fine")
        stage = STAGES[self._index]
        question = self.question() or ""
        feedback = self._feedback(stage, question, answer.strip())
        self.answers.append(answer.strip())
        self._index += 1
        return SocraticTurn(stage=stage, feedback=feedback, question=self.question(), done=self.done)

    def _feedback(self, stage: str, question: str, answer: str) -> str:
        if self.client is None:
            return f"Recorded your answer for the {stage} stage."
        reply = run_copilot(
            "AI43",
            SOCRATIC_FEEDBACK_PROMPT.name,
            {"stage": stage, "topic": self.topic, "question": question, "answer": answer},
            client=self.client,
        )
        return reply.text.strip()
