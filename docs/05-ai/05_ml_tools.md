# Machine-learning tools

The laboratory includes machine-learning tools for four jobs: guessing a closed form for a sequence, training a surrogate for membership, detecting anomalies in a sweep and discovering linear relations among quantities. Each tool proposes an answer, and each proposal is checked against exact data. None of them replaces an exact result, and the labels of their outputs say so.

## Sequence guessing

Given the first terms of a sequence, the function `guess_closed_form` searches a fixed set of families: polynomials, exponentials, binomial families and a built-in table. It keeps a candidate only if the candidate reproduces terms that were held out of the fit. For the Fibonacci numbers the search finds the table entry, and it reports that the closed form is a conjecture because the search covers only the families it knows:

```python
>>> from amplituhedron.ai.sequences import guess_closed_form
>>> found = guess_closed_form([1, 1, 2, 3, 5, 8, 13])
>>> found.value["family"], found.value["held_out"]
('table', ['8', '13'])
>>> found.provenance.status.value
'conjectural'

```

## Surrogates

A surrogate is a trained model that predicts membership from features of a point, such as its brackets. It is fast, and it is trained on exact labels from the membership test. The function `train_membership_surrogate` returns a model with a held-out test split. A surrogate can miss a point that the exact test would find, so its predictions are used to direct a search and never to report a result. The exact report for one point is given by `membership_report`:

```python
>>> from amplituhedron.ai.surrogate import membership_report
>>> from amplituhedron.sdk.lab import Lab
>>> Z = Lab(seed=1).external_data("moment")
>>> membership_report([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], Z, 4).value["inside"]
False

```

## Anomaly detection

In a parameter sweep, a single record can be far from the others. The robust z-score uses the median and the median absolute deviation, which a few extreme values cannot move, and the function `flag_anomalies` marks the records whose score passes a threshold:

```python
>>> from amplituhedron.ai.sweep_anomaly import robust_z_scores, flag_anomalies
>>> robust_z_scores([1, 2, 3, 4, 100]).value[-1] > 3.5
True
>>> flagged = flag_anomalies([{"n": 1, "v": 1.0}, {"n": 2, "v": 1.1},
...                           {"n": 3, "v": 0.9}, {"n": 4, "v": 50.0}], "v")
>>> [record["index"] for record in flagged.value["flagged"]]
[3]

```

An anomaly is a reason to look again at a run, and the look is done with the exact tools.

## Relation discovery

The function `find_linear_relations` searches for small polynomial relations among columns of a table, such as a relation $a^2 - \tfrac12 ab = 0$ that holds on every row. It checks each candidate on all rows and reports how many rows it verified. A relation found in this way is a conjecture until it is proved:

```python
>>> from amplituhedron.ai.relations import find_linear_relations
>>> rows = find_linear_relations({"a": [1, 2, 3, 4, 5, 6], "b": [2, 4, 6, 8, 10, 12]}, max_terms=2)
>>> rows.value[0]["size"], rows.value[0]["verified_rows"]
(2, 6)
>>> rows.provenance.status.value
'conjectural'

```

The figure shows the five-term identity of the Rogers dilogarithm, which the laboratory checks at increasing precision and which is an exact identity of the classical functions:

![Points falling along a straight dashed line on a logarithmic vertical axis](../_static/figures/five_term.png)

The largest residual of the five-term identity of the Rogers dilogarithm over 25 points of the unit square, for working precisions from 15 to 120 digits, which stays at the size of the last digit carried.

## Why these tools never replace exact results

A surrogate can be wrong on a point it has not seen, a sequence family can miss the closed form, and a relation found on a table may fail on new rows. The laboratory therefore keeps the exact test beside each tool, and every output carries its status: a guess is `conjectural`, a numerical study is `numeric`, and only an exact computation is `exact`.

## Status

The sequence guess, the relation search and the anomaly score are numerical or conjectural and are labelled that way. The five-term identity is a classical theorem [Zagier2007], and the figure is a numerical check of it at stated precisions. The API pages for this section are {doc}`sequences <../api/generated/amplituhedron.ai.sequences>`, {doc}`surrogate <../api/generated/amplituhedron.ai.surrogate>` and {doc}`relations <../api/generated/amplituhedron.ai.relations>`. The related notebook is `notebooks/21_research_pattern_discovery.ipynb`.
