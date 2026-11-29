# Research copilots

A copilot is a focused assistant for one research task. The laboratory offers copilots for asking questions, explaining objects, examining conjectures, finding literature, planning experiments and writing reports. Each copilot uses the same tools and grading as the general assistant, and the examples below run offline with the mock provider.

## Asking

The method `ask` on the laboratory answers a question with the graded tools. In the example the script calls the tool for the number of cells and then states the answer, and the result carries the label:

```python
>>> from amplituhedron.sdk.lab import Lab
>>> from amplituhedron.ai.mock import mock_client, text_reply, tool_call_reply
>>> script = [tool_call_reply("count_cells", {"k": 2, "n": 4}),
...           text_reply("Gr(2,4) has 33 positroid cells.")]
>>> answer = Lab(seed=1).ask("How many cells does Gr(2,4) have?", client=mock_client(script=script))
>>> answer.label.value
'verified-by-computation'

```

## Explaining

The method `explain` gives the definition of a topic from the library's glossary, with the example and the references that the glossary keeps for it. The glossary is a fixed list of topics, and an unknown topic raises an error that lists the known ones:

```python
>>> Lab(seed=1).explain("sign flips").references
('ArkaniHamedThomasTrnka2018',)

```

## Literature

The literature copilot cites entries of the reference database, and citation keys that the database does not contain are removed from its answers. The function `get_reference` returns the entry for a key:

```python
>>> from amplituhedron.ai.literature import get_reference
>>> get_reference("Postnikov2006").title
'Total positivity, Grassmannians, and networks'

```

The removal is done by `strip_unknown_citations`, which takes the text and the set of known keys and returns the cleaned text together with the keys it kept and the keys it removed. A citation to a key outside the database is therefore never shown as a reference:

```python
>>> from amplituhedron.ai.copilot import strip_unknown_citations
>>> text, kept, removed = strip_unknown_citations("See [Postnikov2006] and [Fake2099].", {"Postnikov2006"})
>>> kept, removed
(['Postnikov2006'], ['Fake2099'])

```

## Running a copilot

Every copilot is a named prompt that runs with a client, an optional list of tools and an optional set of evidence, and the function `run_copilot` returns an answer with its label. The client argument is what makes the copilots testable: a test passes the offline mock, and a notebook passes a configured provider, and the same code runs in both places.

## Conjectures, planning and writing

The conjecture assistant works on the catalogue of statements and proposes tests of conjectures. Its suggestions are labelled `speculative` in the sense of the answer labels, because they are meant to be tested. The planner turns a research question into a list of registered experiment tasks, and the report writer assembles records into a document with tables and definitions.

## Status

The examples on this page are exact computations with the offline mock, and the literature and glossary lookups are exact. The suggestions of the conjecture assistant are proposals and not results. The API pages for this section are {doc}`ask <../api/generated/amplituhedron.ai.ask>`, {doc}`literature <../api/generated/amplituhedron.ai.literature>` and {doc}`conjecture assistant <../api/generated/amplituhedron.ai.conjecture_assistant>`. The related notebook is `notebooks/21_research_pattern_discovery.ipynb`.
