# Status of statements

Every result of the laboratory carries one of seven status labels, which say how confident the result is and how it was obtained. The labels are attached to the statements of the mathematics catalogue, which the library stores with their references and the code that implements them. This page explains how the labels combine, and it lists the catalogue as the library reads it.

## The seven labels

Labels run from the strongest to the weakest. A published theorem carries `theorem`, an exact computation carries `exact`, a numerical result with a rigorous enclosure carries `certified`, and a floating-point or multi-precision value with a stated tolerance carries `numeric`. The weaker labels are `experimental` for algorithms whose scope is still being established, `conjectural` for statements supported by evidence but not proved, and `ai-unverified` for text from the assistant that no computation or citation has confirmed.

```python
>>> from amplituhedron.core.status import Status
>>> [s.value for s in Status]
['theorem', 'exact', 'certified', 'numeric', 'experimental', 'conjectural', 'ai-unverified']

```

## How labels propagate

A combined result inherits the weakest label of its inputs. The weakest label is the one with the largest rank, and `theorem` and `exact` share the top rank. A theorem combined with a numeric value is therefore numeric, because the numeric step is what limits the confidence of the result:

```python
>>> from amplituhedron.core.status import Status, weakest
>>> weakest(Status.THEOREM, Status.NUMERIC).value
'numeric'
>>> Status.EXACT.rank, Status.NUMERIC.rank
(0, 3)

```

Assumptions and references are carried along with the label. A result that depends on a conjecture is labelled `conjectural` even when every computation it uses is exact.

## The catalogue

The catalogue holds the statements that the documentation cites. Its summary counts the statements by status, and the doctest below reads them from the library:

```python
>>> from amplituhedron.research.theorems import load_statements, status_summary
>>> len(load_statements())
26
>>> status_summary()["by_status"]
{'conjecture': 2, 'theorem': 24}

```

Two statements are conjectures: the sufficiency direction of the sign-flip description for $m=4$, and the positivity of the canonical function. Their labels are shown in the table, and the pages of the mathematics section do not treat them as theorems.

| Identifier | Kind | Statement | Status |
|---|---|---|---|
| `def.positive-grassmannian` | definition | Totally non-negative Grassmannian | theorem |
| `def.positroid-cell` | definition | Positroid cell | theorem |
| `def.necklace` | definition | Grassmann necklace | theorem |
| `def.amplituhedron` | definition | Tree amplituhedron | theorem |
| `def.canonical-form` | definition | Canonical form | theorem |
| `thm.cells` | theorem | Cell decomposition | theorem |
| `thm.oh` | theorem | Oh's theorem | theorem |
| `thm.dimension` | theorem | Dimension of a positroid cell | theorem |
| `thm.ball` | theorem | Topology of the totally non-negative Grassmannian | theorem |
| `thm.gale` | theorem | Gale evenness | theorem |
| `thm.signflip-m1` | theorem | Sign-flip description for m = 1 | theorem |
| `thm.signflip-m2` | theorem | Sign-flip description for m = 2 | theorem |
| `thm.signflip-m4-necessity` | theorem | Sign conditions for m = 4 (necessity) | theorem |
| `conj.signflip-m4` | conjecture | Sign-flip description for m = 4 (sufficiency) | conjecture |
| `thm.kermit` | theorem | Triangulation of the m = 2 amplituhedron | theorem |
| `thm.bcfw` | theorem | BCFW tilings of the m = 4 amplituhedron | theorem |
| `thm.parity` | theorem | Parity duality | theorem |
| `thm.polytope-form` | theorem | Canonical form of a convex polytope | theorem |
| `conj.positive-form` | conjecture | Positivity of the canonical function | conjecture |
| `thm.scott` | theorem | Cluster structure of the Grassmannian | theorem |
| `thm.cluster-adjacency-bcfw` | theorem | Cluster adjacency for BCFW tiles | theorem |
| `thm.parke-taylor` | identity | Parke-Taylor formula | theorem |
| `thm.kk-bcj` | identity | Kleiss-Kuijf and BCJ relations | theorem |
| `thm.hodges` | identity | Momentum twistors | theorem |
| `thm.nmhv` | identity | NMHV tree amplitude | theorem |
| `thm.five-term` | identity | Five-term relation | theorem |

## Figure

![The seven status labels with the rank meter that orders them](../_static/figures/status_legend.png)

The seven labels in order of confidence, with a meter showing the rank used when results are combined.

## Status

:::{note}
**Status.** This page describes the labelling system and the catalogue. The catalogue entries are theorems, definitions, identities and conjectures as listed, and each carries its own references. The doctests are exact computations. The API pages are {doc}`status <../api/generated/amplituhedron.core.status>` and {doc}`theorems <../api/generated/amplituhedron.research.theorems>`. The related notebook is `notebooks/22_independent_verification_benchmarking.ipynb`.
:::
