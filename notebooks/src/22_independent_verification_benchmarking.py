# %% [markdown]
# # 22 · Independent verification and benchmarking
#
# **Objectives**
#
# - Check results by independent algorithms, by documented benchmarks, by properties on random cases and by stored
#   baselines, and understand what each kind of check can and cannot establish.
# - Record the environment of a computation.
# - Assemble a validation summary table of this library.
# - See how the assistant layer labels its own output, using the offline mock so that no key or network is needed.
#
# **Prerequisites.** Notebooks 10 and 12. This notebook closes the series.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01, and one more: `ai-unverified`, for text produced by a language model that no computation has checked.

# %%
# %matplotlib inline
import pathlib
import tempfile
from fractions import Fraction

from IPython.display import Markdown, display

from amplituhedron.ai import ask_laboratory, mock_client, registered_tools
from amplituhedron.ai.mock import text_reply, tool_call_reply
from amplituhedron.core import Status, feature_status
from amplituhedron.experiments import (
    ExperimentConfig,
    capture_environment,
    check_baseline,
    record_baseline,
    run_regression_suite,
    verify_reproducible,
)
from amplituhedron.numerical import cross_validate, methods, register_method, unregister_method
from amplituhedron.physics import list_benchmarks, run_all_benchmarks
from amplituhedron.positroids import count_cells, enumerate_cells
from amplituhedron.research import bibliography_markdown, properties, run_property, status_summary
from amplituhedron.tree import moment_curve_data
from amplituhedron.viz import plot_benchmark_comparison

workspace = pathlib.Path(tempfile.mkdtemp())

# %% [markdown]
# ## 1. The cross-validation registry
#
# For several tasks the library holds more than one algorithm. `cross_validate` runs them all and compares every
# pair. The value of the check depends on how independent the methods are: two routes through the same subroutine
# confirm little.

# %%
tasks = ("det", "cell_dimension", "cell_of_matrix", "canonical_function_k1", "boundaries")
{task: methods(task) for task in tasks}

# %%
cell = enumerate_cells(2, 5)[12]
checks = {
    "cell_dimension": cross_validate("cell_dimension", cell),
    "canonical_function_k1": cross_validate(
        "canonical_function_k1", [[1, Fraction(1, 3), 2]], moment_curve_data([-2, -1, 0, 1, 2], 3)
    ),
    "det": cross_validate("det", [[2, 1, 0], [1, 3, 1], [0, 1, 4]]),
}
{
    task: (result.value["agree"], result.status.value, len(result.value["values"]))
    for task, result in checks.items()
}

# %% [markdown]
# The registry is open. A deliberately wrong method, registered here and removed again, shows what a disagreement
# looks like: the report names the pairs that differ instead of returning a bare `False`.

# %%
register_method("det", "wrong_sign", lambda matrix: -checks["det"].value["values"]["exact_fraction"])
try:
    disagreement = cross_validate("det", [[2, 1, 0], [1, 3, 1], [0, 1, 4]])
finally:
    unregister_method("det", "wrong_sign")
(
    disagreement.value["agree"],
    [pair for pair in disagreement.value["disagreements"] if "wrong_sign" in pair][:3],
    "wrong_sign" in methods("det"),
)

# %% [markdown]
# ## 2. The benchmark library
#
# A benchmark recomputes a result that is documented in the literature and compares it with a literal value stored
# next to its reference. Benchmarks anchor the code to published mathematics at fixed points.

# %%
benchmarks = run_all_benchmarks()
catalogue = {benchmark.key: benchmark for benchmark in list_benchmarks()}
rows = ["| benchmark | references | passed | status |", "| --- | --- | --- | --- |"]
rows += [
    f"| {catalogue[key].title} | {', '.join(catalogue[key].reference_keys)} | {result.value['passed']} | `{result.status.value}` |"
    for key, result in benchmarks.items()
]
display(Markdown("\n".join(rows)))

# %%
fig = plot_benchmark_comparison({key: float(result.value["passed"]) for key, result in benchmarks.items()})

# %% [markdown]
# ## 3. Property tests
#
# A property is a statement that should hold for *every* input of some kind. It is checked on seeded random cases, and
# a failure comes with the case that broke it. Passing is `experimental`.

# %%
property_results = {name: run_property(name, trials=30, seed=2) for name in properties()}
rows = ["| property | cases | passed | status |", "| --- | --- | --- | --- |"]
rows += [
    f"| `{name}` | {result.value['checked']} | {result.value['passed']} | `{result.status.value}` |"
    for name, result in property_results.items()
]
display(Markdown("\n".join(rows)))

# %% [markdown]
# ## 4. Regression baselines
#
# A baseline stores today's value so that tomorrow's code can be compared with it. Exact baselines must match
# exactly; numeric ones within a stated tolerance; timing baselines only produce warnings. A baseline protects against
# change. It says nothing about whether the stored value was right in the first place, which is the job of sections
# 1 to 3.

# %%
record_baseline("cells-of-Gr-2-5", count_cells(2, 5), directory=workspace)
record_baseline("pentagon-form", Fraction(66, 35), directory=workspace)
record_baseline("condition-number", 15.36, kind="numeric", tolerance=1e-6, directory=workspace)
baseline_checks = {
    "unchanged exact value": check_baseline("cells-of-Gr-2-5", 131, directory=workspace),
    "changed exact value": check_baseline("cells-of-Gr-2-5", 132, directory=workspace),
    "exact fraction": check_baseline("pentagon-form", Fraction(66, 35), directory=workspace),
    "numeric within tolerance": check_baseline("condition-number", 15.3600004, directory=workspace),
    "numeric outside tolerance": check_baseline("condition-number", 15.37, directory=workspace),
}
{name: outcome["passed"] for name, outcome in baseline_checks.items()}

# %%
suite = run_regression_suite(directory=workspace)
[(row["name"], row["kind"], row["reason"]) for row in suite.value["results"]], suite.value["passed"]

# %% [markdown]
# The built-in suite found no stored baselines in this temporary folder and says so for each entry, rather than
# reporting a pass it did not earn.

# %% [markdown]
# ## 5. Reproducibility metadata
#
# Every experiment record carries the environment it ran in: interpreter, platform, package versions, source revision,
# precision and seed. Only the field names are shown here, because the values differ from machine to machine, which is
# the point of recording them.

# %%
environment = capture_environment(precision_digits=50, seed=2026)
config = ExperimentConfig("form independence", "form_independence", {"n": 6, "m": 2}, seed=2026)
sorted(environment), sorted(environment["packages"])[:6], verify_reproducible(config, times=2)

# %% [markdown]
# ## 6. A validation summary
#
# Putting the layers together. The table counts what was checked in this notebook and at which level of confidence.
# It is a summary of evidence, and the last column says what kind.

# %%
statements = status_summary()
features = feature_status()
summary = [
    (
        "theorem catalogue: statements with resolvable code links",
        f"{statements['resolved_names']} of {statements['implemented_names']}",
        "exact",
    ),
    (
        "cross-validated tasks in agreement",
        f"{sum(result.value['agree'] for result in checks.values())} of {len(checks)}",
        "exact or numeric per task",
    ),
    (
        "literature benchmarks reproduced",
        f"{sum(result.value['passed'] for result in benchmarks.values())} of {len(benchmarks)}",
        "exact, one experimental",
    ),
    (
        "properties with no counterexample in 30 cases",
        f"{sum(result.value['passed'] for result in property_results.values())} of {len(property_results)}",
        "experimental",
    ),
    (
        "baseline comparisons behaving as designed",
        f"{sum(outcome['passed'] for outcome in baseline_checks.values())} pass, {sum(not outcome['passed'] for outcome in baseline_checks.values())} fail as intended",
        "exact",
    ),
]
rows = ["| layer | result | kind of evidence |", "| --- | --- | --- |"]
rows += [f"| {layer} | {result} | {kind} |" for layer, result, kind in summary]
display(Markdown("\n".join(rows)))
sorted({row["kind"] for row in features})

# %% [markdown]
# ## 7. The assistant, with the offline mock
#
# The library includes an optional assistant that can call the laboratory's tools. Its outputs are held to the same
# standard as everything else: a statement is labelled `verified-by-computation` only when the numbers in it are
# supported by tool results from the same conversation. Otherwise it is `unverified`, and the unsupported numbers are
# listed.
#
# The mock client below replays a scripted conversation, so the behaviour can be shown without any provider, key or
# network. Three scripts answer the same question.

# %%
question = "How many cells does the positive Grassmannian Gr(2, 5) have?"
scripts = {
    "calls the tool, reports its result": [
        tool_call_reply("count_cells", {"k": 2, "n": 5}),
        text_reply("Gr(2, 5) has 131 positroid cells."),
    ],
    "calls the tool, reports another number": [
        tool_call_reply("count_cells", {"k": 2, "n": 5}),
        text_reply("Gr(2, 5) has 140 positroid cells."),
    ],
    "answers from memory": [text_reply("Gr(2, 5) has 131 positroid cells.")],
}
answers = {
    name: ask_laboratory(question, client=mock_client(script=script)) for name, script in scripts.items()
}
rows = ["| scripted behaviour | label | warnings |", "| --- | --- | --- |"]
rows += [
    f"| {name} | `{answer.label.value}` | {'; '.join(answer.warnings) or 'none'} |"
    for name, answer in answers.items()
]
display(Markdown("\n".join(rows)))

# %% [markdown]
# The third row deserves a second look. The answer is *correct*, and it is still labelled `unverified`, because
# nothing in the conversation computed it. Being right is not the criterion; being checked is.

# %%
display(Markdown(answers["calls the tool, reports its result"].to_markdown()))
len(registered_tools())

# %% [markdown]
# ## Validation

# %%
assert all(len(methods(task)) >= 2 for task in tasks)
assert all(result.value["agree"] for result in checks.values())
assert checks["canonical_function_k1"].status is Status.EXACT
assert not disagreement.value["agree"] and "wrong_sign" not in methods("det")
assert all(result.value["passed"] for result in benchmarks.values()) and len(benchmarks) >= 10
assert all(
    result.value["passed"] and result.status is Status.EXPERIMENTAL for result in property_results.values()
)
assert [outcome["passed"] for outcome in baseline_checks.values()] == [True, False, True, True, False]
assert suite.value["passed"] and len(suite.value["unrecorded"]) == len(suite.value["results"])
assert {"python", "platform", "packages", "precision_digits", "seed"} <= set(environment)
assert environment["seed"] == 2026 and verify_reproducible(config, times=2)
assert statements["resolved_names"] == statements["implemented_names"]
labels = [answer.label.value for answer in answers.values()]
assert labels == ["verified-by-computation", "unverified", "unverified"]
assert "140" in answers["calls the tool, reports another number"].warnings[0]
assert all(answer.provider == "mock" for answer in answers.values())
assert len(registered_tools()) >= 20
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **What each layer establishes**
#
# | Check | Establishes | Does not establish |
# | --- | --- | --- |
# | cross-validation | two implementations agree on these inputs | that both are right when they share an assumption |
# | benchmark | the code reproduces a published value | anything away from that point |
# | property test | no counterexample among the cases tried | the property |
# | baseline | nothing changed since the value was stored | that the stored value was right |
# | exact computation | the stated number, for the stated input | the general theorem |
# | assistant label | whether a tool computed the numbers in the answer | that the reasoning around them is sound |
#
# **Exact computations**
#
# - Three cross-validations in agreement; an injected wrong method detected and reported by name.
# - All literature benchmarks reproduced.
#
# **Numerical and experimental evidence**
#
# - Every registered property holds on 30 seeded cases (`experimental`).
# - A numeric baseline accepts a change of $4 \cdot 10^{-7}$ and rejects a change of $10^{-2}$ at tolerance $10^{-6}$.
#
# **Limitations**
#
# - The assistant was exercised only with the offline mock. Its behaviour with a live provider depends on the model,
#   and the labelling guardrail matches numbers, not meanings: it can miss an unsupported claim that contains no
#   number, and it can be satisfied by a number that a tool returned for a different question.
# - Independence of the cross-validated methods is partial: several share the exact determinant.
#
# **Open questions**
#
# - The research questions collected across the series remain open: the sign-flip characterisation for $m = 4$
#   (notebook 05) [ArkaniHamedTrnka2014], the boundary stratification for $n > k + m$ (notebook 06), positivity of canonical functions
#   (notebook 08) [ArkaniHamedBaiLam2017], and cluster adjacency (notebook 17). The purpose of this library is to make each of them easy to
#   test, and hard to mistake for settled.

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["ArkaniHamedTrnka2014", "ArkaniHamedBaiLam2017"])))

# %% [markdown]
# ---
# Previous: [21 · Research data mining and pattern discovery](21_research_pattern_discovery.ipynb)
