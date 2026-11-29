# Tools, agent and guardrails

This page explains how the assistant reaches the exact engines: a registry of tools, a loop in which a model may call those tools, a grading step that checks every answer and a transcript of each exchange. Each tool computes exact values, and a model cannot introduce a number that the tools have not produced.

## The tool registry

A tool is a Python function with typed arguments and a docstring. The decorator `tool` registers it, and the registry then holds its name, its description and its argument schema. The laboratory registers a set of tools that wrap the positroid, Grassmannian, tree, form, cluster and physics functions, so a question about a cell or a membership test can be answered by the tool that computes it:

```python
>>> from amplituhedron.ai.toolkit import registered_tools, tool_specs
>>> "count_cells" in registered_tools()
True
>>> [spec.name for spec in tool_specs(["count_cells", "cluster_count"])]
['count_cells', 'cluster_count']

```

A tool is called with a dictionary of arguments. The arguments are validated against the schema first, and the result records whether the call succeeded and the status of its value:

```python
>>> from amplituhedron.ai.toolkit import call_tool
>>> call_tool("count_cells", {"k": 2, "n": 5})
{'ok': True, 'result': 131, 'status': 'exact', 'tool': 'count_cells'}

```

## The loop

The function `run_agent` sends the conversation to a client, executes each tool call the model makes, returns the results to the model and repeats until the model gives a final answer or the step limit is reached. The default limit is eight model requests. The run records the final text, the tool events, the usage and whether it finished:

```python
>>> from amplituhedron.ai.agent import run_agent
>>> from amplituhedron.ai.mock import mock_client, text_reply, tool_call_reply
>>> script = [tool_call_reply("count_cells", {"k": 2, "n": 5}),
...           text_reply("Gr(2,5) has 131 positroid cells.")]
>>> run = run_agent(mock_client(script=script), "How many cells in Gr(2,5)?", tools=["count_cells"])
>>> run.final_text, run.completed, run.steps
('Gr(2,5) has 131 positroid cells.', True, 2)

```

Two model requests were made: one that called the tool and one that gave the answer. The loop never executes a tool that was not offered, so the model cannot reach a function outside the list it was given.

## Verification-first grading

After the loop, the answer is graded. The grader extracts each number from the text and checks it against the numbers that the tools returned in the same exchange. An answer whose numbers all come from tools is labelled `verified-by-computation`, and any number that no tool returned lowers the label, so a correct answer that was not computed stays `unverified`. The figure shows three conversations and the label each one receives.

![A row of five boxes joined by arrows above a table of three example answers with their labels](../_static/figures/guardrail_flow.png)

How an assistant answer is graded: the model may call tools, the tools compute exactly, and the answer is labelled verified only when every number in it was returned by a tool in the same exchange, which three scripted conversations show.

## Transcripts

Each exchange is recorded as a transcript when the configuration allows it. The transcript holds the messages, the tool calls and their results, with secrets removed by the same redaction that applies to requests. Transcripts let a reader replay an answer and check its grading, and the setting `store_transcripts` turns the recording off.

## Status

The tool results, the loop and the grading are exact computations: the grader works on the numbers in the text, and the tests check it on scripted conversations. A label is a statement about how an answer was produced, so it is not a theorem about mathematics. The API pages for this section are {doc}`toolkit <../api/generated/amplituhedron.ai.toolkit>`, {doc}`agent <../api/generated/amplituhedron.ai.agent>` and {doc}`guardrails <../api/generated/amplituhedron.ai.guardrails>`. The related notebook is `notebooks/22_independent_verification_benchmarking.ipynb`.
