# Limitations and roadmap

The laboratory is precise about what it has computed, and this page states where that precision stops. Each statement the library makes carries one of its statuses, and a result that is numeric, experimental or conjectural is never presented as a theorem. The page lists what is exact, what is not, which optional parts can be absent, and the next steps the project has documented.

## What is exact

The core computations are exact over the rationals. These include the positivity tests on Grassmannian minors, the enumeration of positroid cells, the mapping of a positive matrix into the amplituhedron for the cases in the benchmark library, and the canonical functions for $k = 1$ and for $m = 2$ [ParisiShermanBennettWilliams2023]. Each of these carries the status *exact* or *theorem* in its own documentation, and the benchmark values on the previous page can be run again to confirm them.

The benchmark statuses in the library are a short list. Running the library's own list shows the two that occur:

```python
>>> from amplituhedron.physics.benchmarks import list_benchmarks
>>> sorted({benchmark.status.value for benchmark in list_benchmarks()})
['exact', 'experimental']

```

## What is numeric or open

Some results are numerical rather than exact, and the library labels them as such. The sufficiency direction of the sign-flip description for $m = 4$ is a conjecture [ArkaniHamedThomasTrnka2018]. The positivity of the canonical function is also a conjecture, and the mathematics section gives its status in a table. The status table is the reference for every statement that is not proved, and {doc}`the status of statements <../02-mathematics/08_status_of_statements>` lists them all.

## What is experimental

A few parts of the library are labelled *experimental* in their docstrings and in the results they return, because their mathematical scope is not settled. They are the push-forward of forms through the amplituhedron map, the candidate boundary strata for $k \ge 2$, the measured factorisation of an amplitude on a multi-particle pole, the positivity conditions of the two-loop four-point amplituhedron, and every run of a property test, which is evidence over the sampled cases only. Timings and fitted scaling exponents are measurements on one machine and carry the same label.

## Optional parts

Some features need packages that are not installed by default. The 3D mesh tests need PyVista, and they are skipped when it is absent, so a machine without PyVista runs fewer tests. The batched kernels can use JAX when it is installed, and the library selects the NumPy implementation otherwise. A test that is skipped for a missing optional package is reported as skipped, and it is never counted as passed.

The assistant has its own limit. Its answers carry one of four labels, *verified-by-computation*, *cited*, *unverified* and *speculative*, and the guardrails may lower a label but never raise it. An answer from a model is therefore only as strong as the computation or the citation behind it, and the label says which of the two it has.

## Documented next steps

The project has listed three extensions that are not yet complete. The first is the canonical form of the amplituhedron for $m = 4$ with $k \ge 2$ and $n > k + 4$. The library has the forms for $k = 1$ and for $n = k + m$, and the sign conditions, but no general form. The second is the loop amplituhedron in general. The library covers two cases only: the one-loop MHV integrand, which it computes as the canonical function of a $k = 2$, $m = 2$ amplituhedron, and an experimental positivity test at two loops and four points. The third is the BCFW cells for $k \ge 2$: the library counts them and uses the BCFW triangulation for $k = 1$, but it does not construct the cells. Each of these is a next step and not a result, and none of them is claimed as finished anywhere in the documentation.

## Status

This page states limits and does not assert a mathematical result. The statements it refers to are labelled in their own sections, and the conjecture for $m = 4$ is cited to [ArkaniHamedThomasTrnka2018]. The related notebook is `notebooks/13_advanced_positive_geometry.ipynb`, and the API page for the assistant's labels is {doc}`labels <../api/generated/amplituhedron.ai.labels>`.
