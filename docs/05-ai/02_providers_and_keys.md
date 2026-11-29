# Providers, models and keys

This page describes the providers that the assistant can use, the environment variables that configure it, the spending budgets and what the library keeps and what it removes. The rules here are the rules in the code: a key is read from the environment, it is never written to a file by the library, and no output reports its value.

## Providers

The provider table lists the providers, their default base addresses and the wire formats each one accepts. OpenAI and xAI use the Chat Completions format, with the Responses format as a second option, and Anthropic uses the Messages format:

```python
>>> from amplituhedron.ai.config import PROVIDERS
>>> PROVIDERS["xai"].base_url
'https://api.x.ai/v1'
>>> PROVIDERS["anthropic"].wires
('anthropic',)

```

The provider `openai-compatible` takes its address from the environment, because a local or hosted server can be anywhere. The provider `mock` is the offline stand-in, and it needs no address and no key.

## Environment variables

Each key is read from its own variable, so no key has to appear in a notebook or a file. The table below names the variables. The laboratory reports only whether a variable is set, never its value:

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | The key of the OpenAI provider |
| `ANTHROPIC_API_KEY` | The key of the Anthropic provider |
| `XAI_API_KEY` | The key of the xAI provider |
| `AMPLITUHEDRON_AI_PROVIDER` | Forces one provider by name |
| `AMPLITUHEDRON_AI_MODEL` | Names the model; without it the best available model is discovered |
| `AMPLITUHEDRON_AI_BASE_URL` | The address of an OpenAI-compatible server or a gateway |
| `AMPLITUHEDRON_AI_API_KEY` | The optional key of an OpenAI-compatible server |

Without a key and without an address the provider is `mock`. The function `describe` reports the configuration of a provider as a dictionary, which holds the name of the key variable and whether it is set, and it contains no key:

```python
>>> from amplituhedron.ai.config import AIConfig, describe
>>> config = AIConfig(provider="openai", model="gpt-x",
...                   base_url="https://api.openai.com/v1", wire="responses")
>>> summary = describe(config)
>>> summary["key_variable"], summary["key_set"], summary["key_required"]
('OPENAI_API_KEY', False, True)

```

## Redaction

Every message that leaves the provider layer passes through a redaction step. The step removes the value of every key variable that is set, and it also removes anything shaped like a key, so an error message cannot echo a secret:

```python
>>> from amplituhedron.ai.secrets import redact
>>> redact("the key sk-demo0123456789abcdefXYZ was rejected")
'the key *** was rejected'

```

## Budgets

A session can be bounded in tokens and in dollars. The default configuration sets a token budget of 200000 and no dollar budget, and a new usage tracker reports no bound until one is set:

```python
>>> config.budget_tokens, config.budget_usd
(200000, None)
>>> from amplituhedron.ai.usage import UsageTracker, usage_report
>>> usage_report(UsageTracker())["budget_tokens"] is None
True
>>> usage_report(UsageTracker())["remaining"]["tokens"] is None
True

```

A tracker enforces the budget it is given. When a session would exceed a bound, the library raises `BudgetExceeded` rather than sending the request. The configuration field `cache` controls whether responses are reused, and it is on by default.

## Privacy

Transcripts of a session are stored by default, and the setting `store_transcripts` turns that off. No request leaves the machine unless a provider has been configured, because the mock provider runs entirely inside the process.

## Status

The provider table, the redaction and the budget arithmetic are exact computations, and the tests check them without a network. A provider may change its interface after this documentation was written, and a request that a provider refuses is reported as a provider error. The API page for the configuration is {doc}`config <../api/generated/amplituhedron.ai.config>`, and the page for the secrets is {doc}`secrets <../api/generated/amplituhedron.ai.secrets>`. The related notebook is `notebooks/12_research_analysis.ipynb`.
