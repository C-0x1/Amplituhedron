# From observation to conjecture

A pattern seen in computed data is an observation, and it becomes a conjecture only when it is written down as a precise statement that a computer can try to refute. The conjecture notebook keeps that record. It stores each statement together with the parameter box it ranges over, a falsifier that must hold at every point of the box, and the outcome of every test. Passing a test raises the status of a conjecture to *supported*, and it never makes the conjecture a theorem.

## States

A conjecture is always in one of four states. It is **open** when it has been recorded but not tested. It is **supported** when a test found no counterexample, which is evidence and not a proof. It is **refuted** when a test found a counterexample, and the counterexample is stored with it. It is **proved-elsewhere** when a reference from the reference database has been attached to it, and the statement is then credited to that source [Lam2015]. The notebook does not give the status *theorem*, so a supported conjecture cannot be promoted by a computation alone.

## Falsifiers

A falsifier is a short expression in the variables of the statement, such as `x * x >= 0`. It is not evaluated with Python's `eval`. The function `check_falsifier` parses it with the standard `ast` module and rejects any name or call that is not allowed. Only the functions `cells`, `min`, `max` and `abs` may be called, and the function `evaluate_falsifier` returns a boolean for a given assignment of the variables. The restriction keeps a notebook shareable: opening someone else's file cannot run their code.

```python
>>> from amplituhedron.research.falsifiers import evaluate_falsifier
>>> evaluate_falsifier("x * x >= 0", {"x": -4})
True
>>> evaluate_falsifier("x > 0", {"x": -1})
False

```

## Recording and testing

A conjecture is added with its statement, its parameter box and its falsifier. The box maps each variable to a pair of integer bounds. The test then checks the falsifier on the points of the box and records how many points it checked and whether the check was exhaustive. The example below records a true statement on a box of seven integers, which the test checks completely:

```python
>>> import tempfile
>>> from pathlib import Path
>>> from amplituhedron.research.conjectures import ConjectureNotebook
>>> path = Path(tempfile.mkdtemp()) / "notebook.json"
>>> notebook = ConjectureNotebook(path)
>>> conjecture = notebook.add("x squared is at least zero", parameters={"x": [-3, 3]}, falsifier="x * x >= 0")
>>> conjecture.id, conjecture.status
('C001', 'open')
>>> outcome = notebook.test(conjecture.id, trials=20, seed=1)
>>> outcome["mode"], outcome["checked"], outcome["status"]
('exhaustive', 7, 'supported')

```

## Refutation and refusals

A false statement is refuted by the first point at which its falsifier fails. The next example records a statement that is false, and the test stores the counterexample. A refuted conjecture cannot afterwards be marked as proved, and the notebook says so:

```python
>>> from amplituhedron.core.errors import ValidationError
>>> claim = notebook.add("x is always positive", parameters={"x": [-3, 3]}, falsifier="x > 0")
>>> notebook.test(claim.id, trials=20, seed=1)["status"]
'refuted'
>>> try:
...     notebook.mark_proved(claim.id, "Lam2015")
... except ValidationError as error:
...     print(error)
C002 has a recorded counterexample and cannot be marked proved

```

The notebook also refuses a falsifier that calls anything outside the allowed names, which the next example shows:

```python
>>> try:
...     notebook.add("unsafe", falsifier='__import__("os")')
... except ValidationError as error:
...     print(error)
falsifier may only call cells, min, max and abs

```

## Persistence

The notebook is stored as a file, and a new object opened on the same file sees every conjecture that was recorded. The example reopens the file and counts the conjectures:

```python
>>> len(ConjectureNotebook(path))
2

```

The notebook `notebooks/21_research_pattern_discovery.ipynb` covers the wider search for patterns, and the API pages for this page are {doc}`conjectures <../api/generated/amplituhedron.research.conjectures>` and {doc}`falsifiers <../api/generated/amplituhedron.research.falsifiers>`.

## Status

The examples on this page are exact computations on small integer boxes. They are checks of the notebook's own rules and not results about positive geometry. The notebook gives the status *supported* to a conjecture that passed its tests, and only a cited reference can give *proved-elsewhere*, as [Lam2015] does for the positivity of the Grassmannian that the notebook builds on. Every statement about the amplituhedron that is proved in the mathematics section is labelled there with its own status, as described in {doc}`the status of statements <../02-mathematics/08_status_of_statements>`.
