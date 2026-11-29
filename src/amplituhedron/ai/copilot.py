"""The single entry point of every assistant feature: prompt, model exchange, guardrails and transcript.

Each assistant feature of the laboratory is a thin function around :func:`run_copilot`. The feature
computes its facts with ordinary laboratory code, passes them as evidence and names a registered prompt.
:func:`run_copilot` then does the same five things for every feature:

1. it renders the prompt and puts the shared ``lab-assistant`` system prompt in front of it;
2. it runs the exchange: an agent loop when tools are offered, a validated JSON completion when a schema is
   given, and a plain completion otherwise;
3. it removes citations whose key is unknown and reports them;
4. it grades the answer against the evidence with :mod:`amplituhedron.ai.guardrails`;
5. it stores a redacted transcript with the conversation and all evidence, unless transcripts are
   switched off.

The answer comes back as an :class:`~amplituhedron.ai.labels.AIResult` tagged with the feature id, so that
no assistant output reaches a notebook without a label.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> from amplituhedron.ai.prompts import PromptTemplate, register_prompt, unregister_prompt
>>> _ = register_prompt(PromptTemplate("doc-cells", "1", "State the number of cells of Gr({{k}}, {{n}})."))
>>> evidence = [{"name": "count_cells", "arguments": {"k": 2, "n": 4}, "result": 33}]
>>> client = mock_client(["Gr(2, 4) has 33 cells."])
>>> result = run_copilot("AI21", "doc-cells", {"k": 2, "n": 4}, client=client, evidence=evidence)
>>> result.label.value, result.feature
('verified-by-computation', 'AI21')
>>> unregister_prompt("doc-cells")
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from amplituhedron.ai.agent import run_agent
from amplituhedron.ai.client import SupportsComplete, get_client
from amplituhedron.ai.grounded import extract_citations, strip_unknown_citations
from amplituhedron.ai.guardrails import catalogue_keys, enforce, grade
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.messages import Message, ToolSpec, Usage, system, user
from amplituhedron.ai.prompts import LAB_ASSISTANT, get_prompt
from amplituhedron.ai.structured import request_json
from amplituhedron.ai.transcripts import TranscriptLogger
from amplituhedron.core.errors import ValidationError

__all__ = ["run_copilot"]


def run_copilot(
    feature: str,
    prompt_name: str,
    variables: Mapping[str, Any],
    client: SupportsComplete | None = None,
    tools: Sequence[ToolSpec | str] | None = None,
    evidence: Sequence[Mapping[str, Any]] | None = None,
    schema: Mapping[str, Any] | None = None,
    citations_from: Collection[str] | None = None,
    *,
    max_steps: int = 8,
    logger: TranscriptLogger | None = None,
) -> AIResult:
    """Run one assistant feature from prompt to labelled result.

    Parameters
    ----------
    feature
        The feature id of the caller, for example ``"AI21"``; it tags the result and the transcript.
    prompt_name
        The name of a registered :class:`~amplituhedron.ai.prompts.PromptTemplate`.
    variables
        The values for the placeholders of the prompt.
    client
        The client to use; ``None`` uses :func:`~amplituhedron.ai.client.get_client`.
    tools
        Tool names or specifications to offer. When given, the exchange is an agent loop and the executed
        tool calls are added to the evidence.
    evidence
        Facts computed by the caller, as records ``{"name", "arguments", "result"}``. Numbers in the answer
        are checked against them.
    schema
        A JSON Schema. When given, the model must answer with a JSON object that satisfies it; the object
        is returned in :attr:`AIResult.data <amplituhedron.ai.labels.AIResult>` and the text is its JSON.
    citations_from
        The keys the answer may cite. ``None`` allows the keys of the reference database and of the
        statement catalogue.
    max_steps
        The largest number of model requests of the agent loop.
    logger
        Where to store the transcript. ``None`` uses the default registry, unless the configuration of the
        client has ``store_transcripts`` switched off.

    Returns
    -------
    AIResult
        The answer with its label, evidence, citations, usage and warnings.

    Raises
    ------
    ValidationError
        If the feature id is empty, the prompt is unknown, a variable is missing, tools and a schema are
        given together, or the model does not produce valid JSON for the schema.
    """
    if not isinstance(feature, str) or not feature.strip():
        raise ValidationError("run_copilot needs the feature id of its caller")
    if tools is not None and schema is not None:
        raise ValidationError("offer tools or request a schema, not both in one exchange")
    template = get_prompt(prompt_name)
    conversation: list[Message] = [
        system(get_prompt(LAB_ASSISTANT).render()),
        user(template.render(**dict(variables))),
    ]
    client = client if client is not None else get_client()
    known = catalogue_keys() if citations_from is None else frozenset(citations_from)
    records = [dict(item) for item in evidence or ()]
    warnings: list[str] = []
    data: dict[str, Any] | None = None
    usage, model, provider = Usage(), "", ""
    if tools is not None:
        run = run_agent(client, conversation, tools=tools, max_steps=max_steps)
        text, conversation = run.final_text, run.messages
        usage, model, provider = run.usage, run.model, run.provider
        records += run.tool_events
        if run.stopped_reason == "max_steps":
            warnings.append(f"the limit of {max_steps} model requests was reached before a final answer")
        elif run.stopped_reason == "length":
            warnings.append("the answer was cut off by the output limit")
    elif schema is not None:
        reply = request_json(client, conversation, schema)
        data = reply.data
        text = json.dumps(data, indent=2, ensure_ascii=False)
        usage, model, provider = reply.usage, reply.model, reply.provider
    else:
        response = client.complete(conversation)
        text, usage, model, provider = response.text, response.usage, response.model, response.provider
        if response.truncated:
            warnings.append("the answer was cut off by the output limit")
    if data is None:
        text, citations, removed = strip_unknown_citations(text, known)
        warnings += [f"unknown citation removed: {key}" for key in removed]
    else:
        citations = extract_citations(text, known)
    result = AIResult(
        text=text,
        label=grade(text, records, citations, known_keys=known),
        evidence=records,
        citations=citations,
        usage=usage,
        model=model,
        provider=provider,
        feature=feature,
        warnings=warnings,
        data=data,
    )
    result = enforce(result, known_keys=known)
    if logger is None:
        config = getattr(client, "config", None)
        logger = TranscriptLogger(enabled=bool(getattr(config, "store_transcripts", True)))
    try:
        logger.log(feature, conversation, text, records, model, provider, template.template_hash, usage)
    except (OSError, sqlite3.Error, ValidationError) as exc:
        result.warnings.append(f"the transcript was not stored: {exc}")
    return result
