"""Redacted transcripts of assistant exchanges, stored in the experiment registry.

Every exchange with a model can be written down for later inspection: the feature that asked, the messages,
the reply, the tool calls, the model and the hash of the prompt template. Records are stored in the
:class:`~amplituhedron.experiments.registry.ExperimentRegistry` under the task name ``ai-transcript``, next to
the laboratory's experiment runs, so that the same tools list, export and delete them.

Before anything is stored, :func:`~amplituhedron.ai.secrets.redact` is applied to every string of the record,
so that API keys never reach the database. Transcripts stay on the local machine. Storing them can be
switched off for a logger (``enabled=False``) or for a whole configuration
(:attr:`AIConfig.store_transcripts <amplituhedron.ai.config.AIConfig>`).

Examples
--------
>>> from amplituhedron.ai.messages import user
>>> from amplituhedron.experiments.registry import ExperimentRegistry
>>> logger = TranscriptLogger(ExperimentRegistry(":memory:"))
>>> key = "sk-" + "a1b2c3d4" * 3
>>> _ = logger.log("AI21", [user(f"my key is {key}")], "I will not repeat it.", model="mock-1")
>>> logger.latest_transcripts(1)[0]["messages"][0]["content"]
'my key is ***'
>>> logger.registry.close()
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from amplituhedron.ai.config import AIConfig
from amplituhedron.ai.messages import Message, Usage
from amplituhedron.ai.secrets import redact
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import to_jsonable
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.experiments.runner import ExperimentRecord

__all__ = ["TRANSCRIPT_TASK", "TranscriptLogger"]

__features__ = ("AI17",)

TRANSCRIPT_TASK = "ai-transcript"
"""The task name under which transcripts are filed in the experiment registry."""


class TranscriptLogger:
    """Write redacted transcripts to an experiment registry and read them back.

    Parameters
    ----------
    registry
        Where to store the records. ``None`` uses the default registry file in the configured data
        directory; it is opened for each operation and closed again, so that a logger can be shared
        between threads.
    enabled
        When false, :meth:`log` stores nothing and returns ``None``.
    """

    def __init__(self, registry: ExperimentRegistry | None = None, enabled: bool = True) -> None:
        self.registry = registry
        self.enabled = bool(enabled)

    @classmethod
    def from_config(cls, config: AIConfig, registry: ExperimentRegistry | None = None) -> TranscriptLogger:
        """A logger that is enabled exactly when ``config.store_transcripts`` is true."""
        return cls(registry, enabled=config.store_transcripts)

    def log(
        self,
        feature: str,
        messages: Sequence[Message | Mapping[str, Any]],
        response_text: str,
        tool_events: Sequence[Mapping[str, Any]] = (),
        model: str = "",
        provider: str = "",
        prompt_hash: str = "",
        usage: Usage | None = None,
    ) -> str | None:
        """Store one exchange and return the id of its record, or ``None`` when the logger is disabled.

        Parameters
        ----------
        feature
            The feature id of the caller, for example ``"AI21"``.
        messages
            The conversation that was sent.
        response_text
            The final text of the model.
        tool_events
            The executed tool calls, as recorded by the agent loop.
        model, provider
            Which model answered.
        prompt_hash
            The :attr:`~amplituhedron.ai.prompts.PromptTemplate.template_hash` of the prompt, if any.
        usage
            Token counts of the exchange.
        """
        if not self.enabled:
            return None
        if not isinstance(feature, str) or not feature.strip():
            raise ValidationError("a transcript needs the feature id of its caller")
        usage = usage or Usage()
        origin = {"feature": feature, "model": model, "provider": provider, "prompt_hash": prompt_hash}
        outputs = {
            "messages": [m.to_dict() if isinstance(m, Message) else dict(m) for m in messages],
            "response_text": str(response_text),
            "tool_events": [dict(event) for event in tool_events],
            "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
        }
        now = datetime.now(UTC).isoformat()
        record = ExperimentRecord(
            id=uuid.uuid4().hex,
            config=ExperimentConfig(feature, TRANSCRIPT_TASK, _redacted(to_jsonable(origin))),
            started=now,
            finished=now,
            duration=0.0,
            outputs=_redacted(to_jsonable(outputs)),
            status="done",
        )
        registry, owned = self._open()
        try:
            return registry.add(record)
        finally:
            if owned:
                registry.close()

    def latest_transcripts(self, n: int = 5) -> list[dict[str, Any]]:
        """The ``n`` most recent transcripts, newest first.

        Each entry has the keys ``id``, ``started``, ``feature``, ``model``, ``provider``, ``prompt_hash``,
        ``messages``, ``response_text``, ``tool_events`` and ``usage``.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValidationError(f"need n >= 1, got {n!r}")
        registry, owned = self._open()
        try:
            records = registry.find(task=TRANSCRIPT_TASK)[::-1][:n]
        finally:
            if owned:
                registry.close()
        return [
            {"id": record.id, "started": record.started, **record.config.parameters, **record.outputs}
            for record in records
        ]

    def _open(self) -> tuple[ExperimentRegistry, bool]:
        """The registry to use and whether this call has to close it."""
        if self.registry is not None:
            return self.registry, False
        return ExperimentRegistry(), True


def _redacted(node: Any) -> Any:
    """Apply :func:`~amplituhedron.ai.secrets.redact` to every string of JSON-compatible data."""
    if isinstance(node, str):
        return redact(node)
    if isinstance(node, dict):
        return {redact(key) if isinstance(key, str) else key: _redacted(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_redacted(item) for item in node]
    return node
