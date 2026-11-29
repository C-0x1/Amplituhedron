# %% [markdown]
# # 21 · Research data mining and pattern discovery
#
# **Objectives**
#
# - Build, store and verify reference datasets of positroid cells.
# - Sample a parameter space reproducibly.
# - Guess closed forms from data, and see a guess fail on a held-out term.
# - Rediscover the Plücker relation from sampled matrices by exact linear algebra, and see how too little data
#   produces relations that are not there.
# - Cluster expressions by their structure.
# - Record what was guessed as conjectures with falsifiers.
#
# **Prerequisites.** Notebooks 07 and 12.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. Everything *found* in this notebook is `conjectural` until something else proves it.

# %%
# %matplotlib inline
import pathlib
import tempfile

import sympy as sp
from IPython.display import Markdown, display

from amplituhedron.ai.relations import find_linear_relations, monomial_library
from amplituhedron.core import Status
from amplituhedron.experiments import ExperimentConfig, random_search, run_sweep, sweep_table
from amplituhedron.grassmannian import maximal_minors, sample_many
from amplituhedron.positroids import (
    build_dataset,
    count_cells,
    f_vector,
    load_dataset,
    save_dataset,
    verify_dataset,
)
from amplituhedron.research import (
    ConjectureNotebook,
    bibliography_markdown,
    cluster_expressions,
    describe_sequence,
    expression_features,
    nearest_expressions,
)
from amplituhedron.viz import plot_histogram, plot_sweep

workspace = pathlib.Path(tempfile.mkdtemp())

# %% [markdown]
# ## 1. Datasets
#
# A dataset lists every cell of $\mathrm{Gr}_{\ge 0}(k, n)$ in every encoding the library knows, with a content hash.
# The hash makes a dataset citable: two people with the same hash have the same data.

# %%
dataset = build_dataset(2, 4)
path = save_dataset(dataset, workspace)
reloaded = load_dataset(2, 4, workspace)
display(
    Markdown(
        f"`{pathlib.Path(path).name}`: {len(dataset['records'])} records, f-vector {dataset['f_vector']}, sha256 `{dataset['sha256'][:16]}…`"
    )
)
dataset["records"][0]

# %%
dimensions = [record["dimension"] for record in dataset["records"]]
bases = [record["num_bases"] for record in dataset["records"]]
fig = plot_histogram(bases, bins=6)
verify_dataset(dataset), reloaded["sha256"] == dataset["sha256"], sorted(set(bases))

# %% [markdown]
# A first, almost trivial piece of mining: the number of bases of a positroid is $1$ for a point cell and
# $\binom{4}{2} = 6$ for the top cell. In between, the dimension does not determine the number of bases: the
# two-dimensional cells have three or four.

# %%
by_dimension = {}
for dimension, count in zip(dimensions, bases, strict=True):
    by_dimension.setdefault(dimension, set()).add(count)
by_dimension

# %% [markdown]
# ## 2. Sampling a parameter space
#
# For larger questions the parameter space cannot be covered by a grid. `random_search` draws points with a seed; the
# sweep then runs like any other, and can be repeated exactly.

# %%
space = {"k": [1, 2, 3], "n": [5, 6, 7]}
points = random_search(space, 6, seed=1)
base = ExperimentConfig("census", "cell_census", {"k": 1, "n": 5}, seed=7)
table = sweep_table(run_sweep(base, points), ["k", "n", "total"])
points == random_search(space, 6, seed=1), table

# %% [markdown]
# ## 3. Guessing closed forms
#
# From datasets come integer sequences, and from sequences come guesses. The number of one-dimensional cells of
# $\mathrm{Gr}_{\ge 0}(2, n)$ for $n = 3, \dots, 8$:

# %%
edges = [f_vector(2, n)[1] for n in range(3, 9)]
edge_fit = describe_sequence(edges)
edges, edge_fit.value["summary"], edge_fit.status.value

# %% [markdown]
# A cubic fits six terms. A cubic has four coefficients, so two terms were not used to determine it: the fit made a
# prediction and the prediction held. That is what gives a fit any value.
#
# The opposite case. Suppose we guess that the total number of cells of $\mathrm{Gr}_{\ge 0}(2, n)$ has the form
# $(a n^2 + b n + c)\,2^n + d n^2 + e n + f$. Six unknowns can be solved from the six values $n = 2, \dots, 7$.

# %%
a, b, c, d, e, f, n = sp.symbols("a b c d e f n")
ansatz = (a * n**2 + b * n + c) * 2**n + d * n**2 + e * n + f
totals = {size: count_cells(2, size) for size in range(2, 9)}
solution = sp.solve([ansatz.subs(n, size) - totals[size] for size in range(2, 8)], [a, b, c, d, e, f])
guess = sp.factor(ansatz.subs(solution))
prediction = guess.subs(n, 8)
guess, prediction, totals[8]

# %% [markdown]
# The formula reproduces all six values it was fitted to, with unconvincing coefficients, and predicts $5209$ for
# $n = 8$. The true count is $5281$. Six parameters fit six numbers whatever the numbers are; only the seventh carried
# information, and it says no.

# %% [markdown]
# ## 4. Rediscovering the Plücker relation
#
# Can a relation among Plücker coordinates be found from data alone? Sample $50$ totally positive $2 \times 4$
# matrices, tabulate their six minors, form all $21$ quadratic monomials, and search for linear relations among at most
# three monomials by exact Gaussian elimination.

# %%
samples = sample_many(2, 4, 50, "wide", seed=3)
columns = {
    f"p{i}{j}": [maximal_minors(sample.matrix)[(i, j)] for sample in samples]
    for i in range(1, 5)
    for j in range(i + 1, 5)
}
found = find_linear_relations(columns, max_terms=3)
display(
    Markdown(
        f"**Status: {found.status.value}.** {found.provenance.details['rows']} rows, {found.provenance.details['monomials']} monomials, warning: {found.provenance.details['warning']}"
    )
)
[
    {monomial: str(coefficient) for monomial, coefficient in relation["terms"].items()}
    for relation in found.value
]

# %% [markdown]
# Exactly one relation: $p_{12}p_{34} - p_{13}p_{24} + p_{14}p_{23} = 0$. The search knew nothing about determinants.
# It is still labelled `conjectural`: the relation holds on $50$ rows, and that it holds identically is a theorem for
# other reasons.
#
# Now the same search with two rows. Any three monomials are linearly dependent on two rows, so every triple gives a
# "relation", with coefficients that betray it.

# %%
starved = find_linear_relations({name: values[:2] for name, values in columns.items()}, max_terms=3)
example = starved.value[0]
(
    len(starved.value),
    len(monomial_library(columns, 2)),
    starved.provenance.details["warning"],
    max(len(str(coefficient)) for coefficient in example["terms"].values()),
)

# %% [markdown]
# All $\binom{21}{3} = 1330$ triples are reported, and the library attaches a warning about the sample size. The
# coefficients are ratios of integers with dozens of digits, which is the usual signature of a relation that is an
# accident of the sample.

# %% [markdown]
# ## 5. Clustering expressions
#
# A small tool for organising results: expressions are described by structural features (counts of operations,
# degree, number of poles), standardised, and grouped by $k$-means. The pool below mixes Parke–Taylor-like
# amplitudes, canonical functions of simplices and polynomial relations.

# %%
pool = [
    "a12**4/(a12*a23*a34*a41)",
    "a13**4/(a12*a23*a34*a45*a51)",
    "d123**2/(y12*y23*y31)",
    "d1234**3/(y123*y234*y341*y412)",
    "p12*p34 - p13*p24 + p14*p23",
    "p13*p25 - p12*p35 - p15*p23",
    "x**2 + y**2 - 1",
    "x*y - z",
]
clustering = cluster_expressions(pool, 3, seed=0)
groups = {}
for expression, label in zip(pool, clustering.labels, strict=True):
    groups.setdefault(label, []).append(expression)
expression_features(pool[0]), list(groups.values())

# %%
nearest_expressions("a24**4/(a12*a23*a34*a41)", pool, 2)

# %% [markdown]
# The rational functions with poles separate from the polynomials. The clustering sees syntax, not mathematics: it
# cannot know that the first group contains amplitudes and canonical functions that are related for deep reasons, and
# its output is a way to sort a notebook of results, labelled `experimental` at best.

# %% [markdown]
# ## 6. Recording conjectures with falsifiers
#
# Each guess of this notebook goes into the conjecture notebook with a falsifier, so that it can be tested again
# whenever more data is available, by anyone.

# %%
notebook = ConjectureNotebook(workspace / "conjectures.json")
overfit = notebook.add(
    "The cells of Gr>=0(2, n) are counted by the six-parameter formula fitted on n = 2..7.",
    parameters={"n": (2, 8)},
    falsifier="4 * cells(2, n) == (9 * n * n - 119 * n + 482) * 2**n - 72 * n * n - 144 * n - 540",
)
bound = notebook.add(
    "Gr>=0(2, n) has more cells than Gr>=0(1, n) for n >= 4.",
    parameters={"n": (4, 8)},
    falsifier="cells(2, n) > cells(1, n)",
)
outcomes = {conjecture.id: notebook.test(conjecture.id) for conjecture in (overfit, bound)}
notebook.add_evidence(
    bound.id,
    "the bound cannot start at n = 3: Gr(2, 3) is dual to Gr(1, 3) and both have 7 cells",
    "consistent",
)
{key: (value["status"], value["checked"], value["counterexample"]) for key, value in outcomes.items()}

# %%
rows = [
    {"n": size, "cells": float(sp.log(totals[size], 2)), "series": "log2 of cells of Gr(2, n)"}
    for size in totals
]
rows += [
    {"n": size, "cells": float(sp.log(guess.subs(n, size), 2)), "series": "log2 of the fitted formula"}
    for size in totals
]
fig = plot_sweep(rows, x="n", y="cells", series="series")

# %% [markdown]
# On a logarithmic scale the refuted formula and the data are indistinguishable. A plot would never have caught the
# error; the exact comparison at $n = 8$ did.

# %% [markdown]
# ## Validation

# %%
assert len(dataset["records"]) == 33 and dataset["f_vector"] == [6, 12, 10, 4, 1]
assert verify_dataset(dataset) and reloaded["sha256"] == dataset["sha256"]
assert by_dimension[0] == {1} and by_dimension[4] == {6} and by_dimension[2] == {3, 4}
assert points == random_search(space, 6, seed=1) and len(table) == 6
assert all(row["total"] == count_cells(row["k"], row["n"]) for row in table)
assert edges == [3, 12, 30, 60, 105, 168] and edge_fit.status is Status.CONJECTURAL
assert edge_fit.value["polynomial"]["degree"] == 3
assert all(guess.subs(n, size) == totals[size] for size in range(2, 8)), "the ansatz fits its six data points"
assert prediction == 5209 and totals[8] == 5281, "and fails on the held-out term"
assert len(found.value) == 1 and found.provenance.details["warning"] is None
assert {monomial: int(value) for monomial, value in found.value[0]["terms"].items()} == {
    "p12*p34": 1,
    "p13*p24": -1,
    "p14*p23": 1,
}
assert len(starved.value) == 1330 and starved.provenance.details["warning"] is not None
assert len(set(clustering.labels)) == 3
assert clustering.labels[4] == clustering.labels[5] != clustering.labels[0] == clustering.labels[1]
assert outcomes[overfit.id]["status"] == "refuted" and outcomes[overfit.id]["counterexample"]["point"] == {
    "n": 8
}
assert (
    outcomes[bound.id]["status"] == "supported"
    and outcomes[bound.id]["checked"] == 5
    and count_cells(2, 3) == count_cells(1, 3) == 7
)
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - The three-term Plücker relation, which the data search recovers; the enumeration of positroid cells behind the
#   datasets [Postnikov2006], [Williams2005].
#
# **Exact computations**
#
# - The dataset of $\mathrm{Gr}_{\ge 0}(2, 4)$ with its hash, saved, reloaded and verified.
# - One exact quadratic relation among the Plücker coordinates of $50$ sampled matrices, and $1330$ spurious ones from
#   two rows.
# - A six-parameter formula that fits six cell counts and misses the seventh by $72$.
#
# **Conjectural results**
#
# - A cubic for the number of one-dimensional cells of $\mathrm{Gr}_{\ge 0}(2, n)$, fitted on six terms with two to
#   spare (`conjectural`).
# - One conjecture refuted at $n = 8$ and one supported on five values, both stored with their falsifiers.
#
# **Experimental results**
#
# - Structural clustering separates rational functions from polynomials in a pool of eight expressions.
#
# **Open questions and cautions**
#
# - A fit that uses as many parameters as data points carries no evidence. Always hold terms back.
# - A relation found from samples needs at least twice as many rows as monomials before it deserves attention, and a
#   proof before it deserves belief.
# - The tools here search small, fixed families of shapes. Absence of a pattern in their output is weak evidence of
#   absence.

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["Postnikov2006", "Williams2005"])))

# %% [markdown]
# ---
# Previous: [20 · High-performance computational geometry](20_high_performance_computational_geometry.ipynb) ·
# Next: [22 · Independent verification and benchmarking](22_independent_verification_benchmarking.ipynb)
