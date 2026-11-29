# %% [markdown]
# # 12 · Research results and analysis
#
# **Objectives**
#
# - Keep a record of experiments that can be queried, exported and rerun.
# - Turn sweeps into tables.
# - Run the benchmark suite, which recomputes documented results of the literature.
# - Look for patterns in integer sequences, and treat what is found as a conjecture, with a status and evidence.
# - Generate a report whose every number carries its provenance.
#
# **Prerequisites.** Notebooks 07 and 10.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. This notebook is where the last two labels do their work.

# %%
# %matplotlib inline
import pathlib
import tempfile

from IPython.display import Markdown, display

from amplituhedron.core import Status
from amplituhedron.experiments import (
    ExperimentConfig,
    ExperimentRegistry,
    ExperimentRunner,
    compare_records,
    grid,
    reproduce,
    run_sweep,
    sweep_table,
)
from amplituhedron.physics import list_benchmarks, run_all_benchmarks
from amplituhedron.positroids import count_cells, f_vector
from amplituhedron.research import (
    ConjectureNotebook,
    bibliography_markdown,
    describe_sequence,
    report_from_experiments,
    run_property,
    status_summary,
)
from amplituhedron.tree import triangulation_size
from amplituhedron.viz import plot_benchmark_comparison, plot_f_vector

workspace = pathlib.Path(tempfile.mkdtemp())

# %% [markdown]
# ## 1. The experiment registry
#
# A finished run is a record: configuration, outputs, validation and the environment it ran in. The registry stores
# records in an SQLite file. Here it lives in a temporary folder; by default it lives in the data directory of the
# library.

# %%
registry = ExperimentRegistry(workspace / "registry.sqlite")
config = ExperimentConfig("census of Gr(2, 5)", "cell_census", {"k": 2, "n": 5}, seed=2026)
record = ExperimentRunner(config).run()
record_id = registry.add(record)
record.status, record.outputs["f_vector"], record.outputs["total"], record.validation

# %% [markdown]
# A record can be run again from its stored configuration, and the two runs compared field by field.

# %%
again = reproduce(registry.get(record_id))
comparison = compare_records(record, again)
comparison["outputs_equal"], sorted(comparison)

# %% [markdown]
# ## 2. Sweep tables
#
# A sweep runs one configuration per point of a grid, and stores every run.

# %%
sweep = run_sweep(config, grid(k=[1, 2, 3], n=[6, 7]), registry=registry)
table = sweep_table(sweep, ["k", "n", "total", "outputs.euler_characteristic", "status"])
fig = plot_f_vector(sweep[3].outputs["f_vector"])
table

# %%
exported = registry.export_jsonl(workspace / "runs.jsonl")
len(registry.latest(50)), exported, len((workspace / "runs.jsonl").read_text(encoding="utf-8").splitlines())

# %% [markdown]
# ## 3. The benchmark suite
#
# Each benchmark recomputes a documented result and compares it with a literal value stored with its reference. A
# benchmark that passes says that the code reproduces the literature at that point; its status is the status of the
# underlying computation.

# %%
benchmarks = run_all_benchmarks()
titles = {benchmark.key: benchmark.title for benchmark in list_benchmarks()}
rows = ["| benchmark | passed | status |", "| --- | --- | --- |"]
rows += [
    f"| {titles[key]} | {result.value['passed']} | `{result.status.value}` |"
    for key, result in benchmarks.items()
]
display(Markdown("\n".join(rows)))

# %%
fig = plot_benchmark_comparison({key: float(result.value["passed"]) for key, result in benchmarks.items()})

# %% [markdown]
# Benchmarks check fixed points. **Properties** check statements on seeded random cases and report a counterexample when
# they find one. Passing is `experimental`: no counterexample among the cases tried.

# %%
property_runs = {
    name: run_property(name, trials=25, seed=1)
    for name in ("plucker_relations", "necklace_roundtrip", "shift_preserves_positivity")
}
{
    name: (result.value["passed"], result.value["checked"], result.status.value)
    for name, result in property_runs.items()
}

# %% [markdown]
# ## 4. Pattern discovery on cell counts
#
# `describe_sequence` tries exact polynomial fits, binomial-type families and a small table of known sequences. Whatever
# it finds is labelled `conjectural`, because a pattern in finitely many terms proves nothing.

# %%
sequences = {
    "cells of Gr(1, n), n = 2..8": [count_cells(1, n) for n in range(2, 9)],
    "0-dimensional cells of Gr(2, n), n = 3..8": [f_vector(2, n)[0] for n in range(3, 9)],
    "kermit cells, k = 2, n = 4..9": [triangulation_size(n, 2, 2) for n in range(4, 10)],
    "BCFW cells, k = 2, m = 4, n = 6..14": [triangulation_size(n, 2, 4) for n in range(6, 15)],
    "cells of Gr(2, n), n = 3..8": [count_cells(2, n) for n in range(3, 9)],
}
descriptions = {name: describe_sequence(terms) for name, terms in sequences.items()}
for name, result in descriptions.items():
    display(
        Markdown(f"- **{name}**: {sequences[name]} — {result.value['summary']} (`{result.status.value}`)")
    )

# %% [markdown]
# Three remarks keep this honest.
#
# - The index $n$ in a fitted formula counts terms from the start of the list, not the $n$ of the Grassmannian.
# - For the first four sequences a proof is known: $2^n - 1$ non-empty subsets, $\binom{n}{2}$ coordinate planes,
#   $\binom{n-2}{2}$ kermit cells and the Narayana numbers. The fit rediscovers them and does not prove them.
# - For the total number of cells of $\mathrm{Gr}_{\ge 0}(2, n)$ the tool finds nothing. No pattern found is a result too:
#   the generating function is known [Williams2005], and it is not of the simple shapes searched here.

# %% [markdown]
# ## 5. The conjecture notebook
#
# A conjecture is recorded with its parameter range and a **falsifier**, a small arithmetic claim that can be evaluated
# at integer points. Testing either finds a counterexample, and the conjecture is refuted, or records the survival as
# evidence, and the status becomes `supported`. It never becomes `proved` by testing.

# %%
notebook = ConjectureNotebook(workspace / "conjectures.json")
good = notebook.add(
    "The number of cells of Gr>=0(1, n) is 2**n - 1.",
    parameters={"n": (1, 8)},
    falsifier="cells(1, n) == 2**n - 1",
)
naive = notebook.add(
    "The number of cells of Gr>=0(2, n) satisfies c(n) = 5 c(n-1) - 2.",
    parameters={"n": (4, 7)},
    falsifier="cells(2, n) == 5 * cells(2, n - 1) - 2",
)
outcomes = {conjecture.id: notebook.test(conjecture.id) for conjecture in (good, naive)}
outcomes

# %% [markdown]
# The second guess fits the first step, $5 \cdot 7 - 2 = 33$, and fails at the next, $5 \cdot 33 - 2 = 163 \ne 131$.
# The first is true for a simple reason, and can be marked as proved by citing where: the cells of
# $\mathrm{Gr}_{\ge 0}(1, n)$ are the non-empty subsets of $[n]$ [Postnikov2006].

# %%
notebook.mark_proved(good.id, "Postnikov2006")
stable = [line for line in notebook.to_markdown().splitlines() if "**Created:**" not in line]
display(Markdown("\n".join(stable)))

# %% [markdown]
# ## 6. Report generation
#
# A report collects experiments and tables and renders them as Markdown, HTML or LaTeX. Each experiment section carries
# its configuration hash, so a number in a report can be traced to the run that produced it.

# %%
report = report_from_experiments(registry.latest(3), "Cell census of small positive Grassmannians")
report.add_section(
    "Reading guide", "Counts are exact. The Euler characteristic is 1 in every case, as for a ball."
)
report.add_table([["k", "n", "cells"], *[[row["k"], row["n"], row["total"]] for row in table]])
report.add_references(["Postnikov2006", "Williams2005", "GalashinKarpLam2022"])
paths = [report.save(workspace / f"report.{suffix}") for suffix in ("md", "html", "tex")]
markdown = report.render_markdown()
excerpt = [line for line in markdown.splitlines()[:16] if "**Run:**" not in line]
display(Markdown("\n".join(excerpt)))
[path.name for path in paths], len(markdown)

# %%
summary = status_summary()
registry.close()
summary

# %% [markdown]
# ## Validation

# %%
assert (
    record.status == "done"
    and record.outputs["total"] == 131
    and record.outputs["f_vector"] == [10, 30, 40, 30, 15, 5, 1]
)
assert comparison["outputs_equal"]
assert all(row["total"] == count_cells(row["k"], row["n"]) for row in table)
assert [row["total"] for row in table][:5] == [63, 127, 473, 1611, 883]
assert all(row["outputs.euler_characteristic"] == 1 for row in table)
assert all(result.value["passed"] for result in benchmarks.values()) and len(benchmarks) >= 10
assert benchmarks["mhv-vs-bg"].status is Status.EXACT
assert all(
    result.value["passed"] and result.status is Status.EXPERIMENTAL for result in property_runs.values()
)
assert all(result.status is Status.CONJECTURAL for result in descriptions.values())
assert descriptions["cells of Gr(1, n), n = 2..8"].value["pattern"]["family"] == "power-of-two"
assert descriptions["kermit cells, k = 2, n = 4..9"].value["pattern"]["family"] == "binomial"
assert descriptions["BCFW cells, k = 2, m = 4, n = 6..14"].value["polynomial"]["degree"] == 4
assert descriptions["cells of Gr(2, n), n = 3..8"].value["pattern"] is None
assert outcomes[good.id]["status"] == "supported" and outcomes[good.id]["checked"] == 8
assert outcomes[naive.id]["status"] == "refuted" and outcomes[naive.id]["counterexample"]["point"] == {"n": 5}
assert notebook.get(good.id).status == "proved-elsewhere"
assert all(path.is_file() for path in paths) and "Configuration hash" in markdown
assert summary["resolved_names"] == summary["implemented_names"]
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Cells of the positive Grassmannian and their enumeration [Postnikov2006], [Williams2005]; the ball property behind
#   Euler characteristic $1$ [GalashinKarpLam2022].
#
# **Exact computations**
#
# - Cell censuses for six pairs $(k, n)$, each stored with its configuration hash and reproduced identically.
# - Every benchmark of the suite reproduces its documented value.
#
# **Numerical evidence**
#
# - Three properties hold on 25 seeded random cases each (`experimental`).
# - Pattern fits for four sequences agree with their known closed forms on all terms supplied (`conjectural` as far as
#   the fit is concerned; the closed forms themselves are theorems).
#
# **Open questions**
#
# - A refuted guess stays in the conjecture notebook with its counterexample. The record of what failed is as much a
#   research result as the record of what survived.
# - The pattern search covers polynomial, binomial-type, Catalan and Narayana shapes only. A sequence it cannot describe
#   may still have a simple description.

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["Postnikov2006", "Williams2005", "GalashinKarpLam2022"])))

# %% [markdown]
# ---
# Previous: [11 · Interactive visualisation](11_visualization.ipynb) ·
# Next: [13 · Advanced positive geometry and boundary stratification](13_advanced_positive_geometry.ipynb)
