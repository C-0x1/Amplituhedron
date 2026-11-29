# Performance

The laboratory is built for correctness first, and it is fast where speed does not compromise the claims. This page covers the three levers that matter: batching the minors of many matrices, using the minimal positivity test instead of all minors, and distributing independent computations over processes with reproducible seeds. It also covers the optional accelerators and the profiling tools, and it states what is measured and what is not.

## Batched minors

The maximal minors of a $k\times n$ matrix are $\binom{n}{k}$ determinants of size $k$. For a batch of matrices, the library computes all of them in one vectorised call, which removes the Python loop over matrices and keeps the work in compiled code. The float64 routine is `minors_float` and its batched form is `minors_batch`. Both convert their input to float64 arrays, so their values are approximations of the exact minors, and exact values come from the exact routines instead.

```python
>>> import numpy as np
>>> from amplituhedron.hpc.batched import minors_batch, is_positive_batch
>>> batch = np.array([[[1.0, 1, 1, 1], [0, 1, 2, 3]], [[1.0, 1, 1, 1], [0, 0, 1, 2]]])
>>> minors_batch(batch).shape
(2, 6)
>>> is_positive_batch(batch)
array([ True, False])

```

The second matrix has a zero minor, so the batched positivity test rejects it. A zero is not treated as positive, and the batched test uses the tolerance given by the caller.

The cost of computing all minors of one matrix grows like $\binom{n}{k}k^3$. The figure below shows the measured time of a batch of one hundred $3\times n$ matrices, with a fitted power law. The number of minors, which grows like $n^3$ for $k=3$, is drawn for comparison.

## The minimal positivity test

Testing total positivity does not require every maximal minor. A minimal set of $k(n-k)+1$ minors suffices: Gasca and Peña showed that the initial minors decide the total positivity of a matrix [GascaPena1992], and in the Grassmannian these minors are the Plücker coordinates of one cluster, the rectangles seed [Scott2006]. For $\mathrm{Gr}(2,5)$ this reduces the test from ten minors to seven:

```python
>>> from amplituhedron.grassmannian.minimal_tests import test_savings, positivity_test_set
>>> test_savings(2, 5)
{'full': 10, 'minimal': 7, 'ratio': 1.4285714285714286}
>>> len(positivity_test_set(3, 6))
10

```

The saving is a constant factor, not a change of order, and the minimal test is a theorem for every $k$ and $n$. The library reports both counts so that the saving is visible.

## Parallel maps

Independent computations, such as a sweep over seeds or over sizes, are run in parallel with `parallel_map`. Each task can receive its own seed, so the results are the same as a serial run. With `process` as the default backend the function must be picklable, which is why the example uses a built-in function:

```python
>>> from amplituhedron.hpc.parallel import parallel_map
>>> parallel_map(abs, [-1, -2, 3], workers=2, backend="process")
[1, 2, 3]

```

The figure compares serial and parallel wall times for a seeded sweep of exact computations, at four numbers of tasks. Starting worker processes has a fixed cost, so the parallel route helps only when there are enough tasks to share it.

## Profiling and scaling

The `profile` context manager records the wall time and the peak memory of a block in a `ProfileRecord`, and `scaling_study` measures a function at several sizes. The exponent of a power law is estimated by a log-log fit, which `fit_exponent` performs:

```python
>>> from amplituhedron.hpc.profiling import fit_exponent
>>> round(fit_exponent([8, 16, 32], [1, 8, 64]), 6)
3.0

```

A measured exponent is a property of the machine and the implementation at that time. The library reports the fit and the raw timings together, and the timings are not used in any mathematical claim.

## Optional accelerators

The JAX backend is optional. It is imported only inside its functions, so the library works without JAX, and `select_backend` chooses between the numpy and JAX implementations for a given size and batch:

```python
>>> from amplituhedron.hpc.jax_backend import select_backend
>>> select_backend(2, 6, 1000) in {"numpy", "jax"}
True

```

The choice depends on what is installed, which is why the example checks the type of answer and not its value.

## Figures

![Runtime of batched minors against the size n, with a fitted power law](../_static/figures/scaling.png)

Wall time of all maximal minors of one hundred $3\times n$ matrices in one batched call, for $n$ from 8 to 24, with a fitted power law.

![Serial against parallel wall time for four numbers of tasks](../_static/figures/parallel.png)

Wall time of a seeded sweep of exact computations, run serially and in a pool of worker processes, where each task has its own seed.

![The number of minors against the size of the minimal positivity test](../_static/figures/minimal_test.png)

The number of maximal minors of a $k\times n$ matrix against the number $k(n-k)+1$ used by the minimal test, for $k=2, 3, 4$ on a logarithmic axis.

## Status

:::{note}
**Status.** The minimal positivity test is a theorem [GascaPena1992, Scott2006], and the counts in the doctests are exact. The batched minors are float64 approximations and are labelled `numeric`. Parallel results equal serial results because each task has its seed, which is an exact property of the implementation. The timings and fitted exponents in the figures are measurements on one machine and are `experimental`. The API pages are {doc}`batched <../api/generated/amplituhedron.hpc.batched>`, {doc}`parallel <../api/generated/amplituhedron.hpc.parallel>`, {doc}`profiling <../api/generated/amplituhedron.hpc.profiling>` and {doc}`minimal_tests <../api/generated/amplituhedron.grassmannian.minimal_tests>`. The related notebook is `notebooks/20_high_performance_computational_geometry.ipynb`.
:::
