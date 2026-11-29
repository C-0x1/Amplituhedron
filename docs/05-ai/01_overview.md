# Overview and principles

This page explains what the assistant is for and the principles that shape it. The assistant is optional, it is provider-agnostic, and every number it states must come from a computation. An answer that does not meet that standard is labelled, so a reader can see how far to trust it.

## Three principles

The first principle is that the assistant is optional. Every function of the laboratory works without it, and the assistant only adds a way to ask questions in plain words. Without any API key in the environment the assistant uses an offline mock, so the tests and the notebooks run without a network.

The second principle is that the assistant is provider-agnostic. The same client talks to OpenAI, Anthropic, xAI and any server that speaks an OpenAI-compatible protocol, and the provider is chosen by configuration rather than by code. The provider page lists the details.

The third principle is that the assistant is grounded in computation. A model may call the laboratory's tools, and the tools compute exact values. A number in an answer counts as verified only when a tool returned it in the same exchange.

## Answer labels

Every answer carries one of four labels. The label is a statement about how the answer was checked, and it is separate from the status of any mathematical statement it mentions:

```python
>>> from amplituhedron.ai.labels import Label
>>> [label.value for label in Label]
['verified-by-computation', 'cited', 'unverified', 'speculative']

```

The meaning of the four labels is fixed by the library. `verified-by-computation` means that every number in the text was returned by a laboratory tool during the same exchange. `cited` means that the text is backed by entries of the catalogues of references, statements and documentation rather than by a computation. `unverified` marks model output that was not checked, and `speculative` marks a suggestion, such as a possible conjecture, that is meant to be tested. Labels are assigned by the guardrails, and they can be lowered but never raised.

The statuses of the laboratory are a separate scale. Text from the assistant that nothing has confirmed carries the status `ai-unverified`, the weakest status in the scale:

```python
>>> from amplituhedron.core.status import Status
>>> Status.AI_UNVERIFIED.value
'ai-unverified'

```

## A verified answer

The mock provider can be scripted, so a test can show how a computation becomes a verified answer. Here the script calls the tool that counts cells and then states the result:

```python
>>> from amplituhedron.ai.mock import mock_client, text_reply, tool_call_reply
>>> from amplituhedron.sdk.lab import Lab
>>> script = [tool_call_reply("count_cells", {"k": 2, "n": 5}),
...           text_reply("Gr(2,5) has 131 positroid cells.")]
>>> answer = Lab(seed=1).ask("How many positroid cells does Gr(2,5) have?", client=mock_client(script=script))
>>> answer.label.value, answer.verified
('verified-by-computation', True)

```

Without the tool call, the same text would be labelled `unverified`, because the number would not come from a computation in the exchange. The figure shows the assistant layer from the provider up to the features built on it.

![Five horizontal bands of labelled tiles stacked from providers at the top to features at the bottom](../_static/figures/ai_architecture.png)

The assistant layer from the provider to the user: a single client in front of several providers, the exact engines behind the tools, guardrails that grade every answer, and the features built on top.

## Status

The labels describe how an answer was checked, and they carry no mathematical status of their own. The theorems that an answer mentions keep the status of their references [Postnikov2006]. The API pages for this section are {doc}`labels <../api/generated/amplituhedron.ai.labels>` and {doc}`status <../api/generated/amplituhedron.core.status>`. The related notebook is `notebooks/12_research_analysis.ipynb`.
