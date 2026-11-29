# %% [markdown]
# # 20 · High-performance computational geometry
#
# **Objectives**
#
# - Compute the maximal minors of thousands of matrices in one vectorised call, and know what is lost against exact
#   arithmetic.
# - Run order-preserving parallel maps with deterministic seeds.
# - Profile time and memory, and fit empirical scaling exponents.
# - Choose between NumPy and the optional JAX backend by measurement.
# - Trade precision for speed knowingly, and use sparse matrices for the cell complex.
#
# **Prerequisites.** Notebooks 03, 10 and 13.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. Everything fast in this notebook is `numeric`.
#
# **A note on the stored outputs.** Timings depend on the machine and on its load. The numbers printed below are from
# one run of the builder; the validation cell asserts only relations that are robust.

# %%
# %matplotlib inline
import time

import mpmath
import numpy as np
from IPython.display import Markdown, display

from amplituhedron.core import AmplituhedronParams
from amplituhedron.grassmannian import classify, maximal_minors, sample_many, to_float_array
from amplituhedron.hpc import (
    benchmark_backends,
    betti_numbers_mod2,
    boundary_matrix,
    brackets_batch,
    chunked,
    default_workers,
    fit_exponent,
    incidence_density,
    is_positive_batch,
    jax_available,
    memory_of,
    minors_batch,
    minors_float,
    parallel_map,
    profile,
    profile_report,
    scaling_study,
    select_backend,
)
from amplituhedron.numerical import maximal_minors_mp
from amplituhedron.positroids import count_all_cells
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import all_brackets, image_point, standard_data
from amplituhedron.viz import plot_scaling

# %% [markdown]
# ## 1. Batched minors
#
# A $k \times n$ matrix has $\binom{n}{k}$ maximal minors. For a stack of $N$ matrices, `minors_batch` gathers all
# $N \binom{n}{k}$ square blocks into one array and calls the determinant once. The result is `float64`.

# %%
samples = sample_many(3, 7, 400, "wide", seed=1)
stack = to_float_array(samples)
with profile() as batched:
    minors = minors_batch(stack)
with profile() as looped:
    one_by_one = np.array([minors_float(matrix) for matrix in stack])
with profile() as exact:
    exact_minors = [maximal_minors(sample.matrix) for sample in samples[:40]]
exact_seconds = exact.wall_seconds * len(samples) / 40
display(
    Markdown(
        f"shape {minors.shape}; batched {batched.wall_seconds * 1e3:.2f} ms, one matrix at a time {looped.wall_seconds * 1e3:.2f} ms, exact (extrapolated from 40) {exact_seconds * 1e3:.0f} ms"
    )
)
bool(np.allclose(minors, one_by_one)), bool(is_positive_batch(stack).all())

# %% [markdown]
# Speed is bought with exactness. Two error measures tell different stories. Relative to the **largest** minor of each
# matrix the float minors are accurate to rounding error. Relative to **each minor itself** the error is larger by
# many orders of magnitude, because a small minor of a matrix with large entries is computed by cancellation. The sign
# of a small minor is exactly what positivity depends on. Here all verdicts still agree with exact arithmetic; near
# the boundary they would not (notebooks 02 and 10), so a float screen is a filter and not a decision.

# %%
scaled_errors, relative_errors = [], []
for index, exact_row in enumerate(exact_minors):
    largest = max(abs(float(value)) for value in exact_row.values())
    for position, value in enumerate(exact_row.values()):
        difference = abs(float(value) - minors[index][position])
        scaled_errors.append(difference / largest)
        relative_errors.append(difference / abs(float(value)))
float_verdict = is_positive_batch(stack[:40])
exact_verdict = [classify(sample.matrix).value == "totally-positive" for sample in samples[:40]]
(
    f"scaled {max(scaled_errors):.1e}",
    f"relative {max(relative_errors):.1e}",
    list(float_verdict) == exact_verdict,
)

# %% [markdown]
# Brackets are batched the same way: all boundary brackets of many points $Y$ in one call.

# %%
params = AmplituhedronParams(n=7, k=3, m=2)
Z = standard_data(params)
points = [image_point(sample.matrix, Z).value for sample in samples[:50]]
label_sets = [(i, i + 1) for i in range(1, 7)]
fast = brackets_batch(np.array(points, dtype=float), np.array(Z, dtype=float), label_sets)
slow = np.array([[float(all_brackets(Y, Z, 2)[labels]) for labels in label_sets] for Y in points])
bracket_error = float((np.abs(fast - slow) / np.abs(slow).max(axis=1, keepdims=True)).max())
fast.shape, f"scaled {bracket_error:.1e}", bool(((fast > 0) == (slow > 0)).all()), bool((slow > 0).all())

# %% [markdown]
# ## 2. Parallel maps
#
# `parallel_map` applies a function to every item and returns the results **in input order**, whatever the order of
# completion. With `seeds`, each task receives its own seed, so a parallel run is reproducible and equal to the serial
# one. On a machine with few cores, or for tasks that take microseconds, the overhead exceeds the gain; the function
# is about correctness first.

# %%
display(Markdown(f"workers available: {default_workers()}"))
serial = parallel_map(count_all_cells, [3, 4, 5, 6, 7], backend="serial")
forked = parallel_map(count_all_cells, [3, 4, 5, 6, 7], workers=2, backend="process")
serial, forked == serial


# %%
def noisy_minimum(size, seed):
    """Smallest of ``size`` random numbers drawn from the task's own seed."""
    return float(np.random.default_rng(seed).random(size).min())


seeds = [11, 12, 13, 14, 15, 16]
first = parallel_map(noisy_minimum, [1000] * 6, workers=3, seeds=seeds, backend="thread")
second = parallel_map(noisy_minimum, [1000] * 6, workers=2, seeds=seeds, backend="thread")
reference = [noisy_minimum(1000, seed) for seed in seeds]
first == second == reference, [len(chunk) for chunk in chunked(range(10), 4)]

# %% [markdown]
# ## 3. Profiling and scaling exponents
#
# How does the cost grow with $n$? For fixed $k$ the number of minors is $\binom{n}{k} \sim n^k / k!$, so the batched
# kernel should scale like $n^k$ once $n$ is large. `scaling_study` measures; `fit_exponent` fits the slope on log-log
# axes. At small sizes two effects pull in opposite directions: $\binom{n}{3} = n(n-1)(n-2)/6$ grows faster than
# $n^3$ locally, and fixed overheads flatten the curve.

# %%
rng = np.random.default_rng(0)
sizes = [8, 10, 12, 14, 16, 20, 24]
study = scaling_study(lambda n: minors_batch(rng.random((100, 3, n))), sizes, repeats=3)
exponent = fit_exponent([row["size"] for row in study], [row["seconds"] for row in study])
fig = plot_scaling([row["size"] for row in study], [row["seconds"] for row in study], exponent=exponent)
print(profile_report(study))
round(exponent, 2)

# %% [markdown]
# The count of minors itself can be fitted the same way, with no timing noise. Over this range its exponent is a
# little above $3$, and it approaches $3$ from above as $n$ grows. A measured exponent near that value means the
# kernel is doing work proportional to the number of minors.

# %%
from math import comb

count_exponent = fit_exponent(sizes, [comb(n, 3) for n in sizes])
round(count_exponent, 3)

# %% [markdown]
# ## 4. NumPy against optional JAX
#
# JAX can compile the same kernel. Whether that helps depends on the batch shape and on the hardware, so the library
# measures before recommending, and recommends JAX only when it is clearly faster. JAX is an optional dependency; when
# it is not installed the answer is NumPy and the benchmark says so.

# %%
benchmark = benchmark_backends(3, 8, 200)
display(Markdown(f"JAX available: {jax_available()}; recommended backend: **{benchmark['recommended']}**"))
sorted(benchmark["timings"]), select_backend(3, 8, 200)

# %% [markdown]
# ## 5. Memory
#
# The batched kernel trades memory for speed: it materialises every $k \times k$ block. For $N$ matrices that is
# $N \binom{n}{k} k^2$ floats before the determinant is taken, which is what limits the batch size, not the time.

# %%
with profile() as record:
    big = minors_batch(rng.random((500, 3, 16)))
blocks = 500 * comb(16, 3) * 9 * 8
memory_of(big), record.peak_bytes, blocks, record.peak_bytes >= blocks

# %% [markdown]
# ## 6. Precision versus speed
#
# Three ways to compute the same minors: `float64`, multi-precision at 50 digits, and exact rationals. It is tempting
# to assume that cost increases in that order. For a small matrix with modest rational entries it does not: exact
# arithmetic beats 50-digit floating point, because the numbers stay small. Multi-precision pays off only when exact
# entries grow large, for instance after long chains of operations. Measure before choosing.

# %%
matrix = samples[0].matrix
timings = {}
start = time.perf_counter()
for _ in range(20):
    float_values = minors_float(np.array(matrix, dtype=float))
timings["float64"] = (time.perf_counter() - start) / 20
start = time.perf_counter()
mp_values = maximal_minors_mp(matrix, 50)
timings["mpmath, 50 digits"] = time.perf_counter() - start
start = time.perf_counter()
exact_values = maximal_minors(matrix)
timings["exact rational"] = time.perf_counter() - start
with mpmath.workdps(60):
    mp_error = max(
        abs(mp_values[subset] - mpmath.mpf(value.numerator) / value.denominator)
        / abs(mpmath.mpf(value.numerator) / value.denominator)
        for subset, value in exact_values.items()
    )
float_error = max(
    abs(float_values[position] - float(value)) / abs(float(value))
    for position, value in enumerate(exact_values.values())
)
(
    {name: f"{seconds * 1e6:.0f} µs" for name, seconds in timings.items()},
    f"{float(mp_error):.1e}",
    f"{float_error:.1e}",
)

# %% [markdown]
# ## 7. Sparse boundary matrices
#
# The boundary matrices of notebook 13 are sparse: each cell has few codimension-one boundaries. The library stores
# them in compressed sparse row format, which is what makes the homology of larger complexes computable.

# %%
sparse = boundary_matrix(2, 6, 4)
dense_bytes = sparse.shape[0] * sparse.shape[1] * 8
(
    sparse.shape,
    sparse.nnz,
    memory_of(sparse),
    dense_bytes,
    round(incidence_density(2, 6), 4),
    betti_numbers_mod2(2, 6),
)

# %% [markdown]
# ## Validation

# %%
assert minors.shape == (400, 35) and np.allclose(minors, one_by_one)
assert batched.wall_seconds < looped.wall_seconds < exact_seconds, "batched < loop < exact, in time"
assert max(scaled_errors) < 1e-12 < max(relative_errors) < 1e-3, (
    "cancellation: small minors lose relative accuracy"
)
assert list(float_verdict) == exact_verdict and all(exact_verdict)
assert fast.shape == (50, 6) and bracket_error < 1e-9 and (slow > 0).all()
assert serial == [16, 65, 326, 1957, 13700] and forked == serial
assert first == second == reference, "seeded parallel runs are reproducible and equal to the serial run"
assert [len(chunk) for chunk in chunked(range(10), 4)] == [4, 4, 2]
assert 1.5 < exponent < 4.5 and 3.0 < count_exponent < 3.5
assert benchmark["recommended"] in ("numpy", "jax") and (
    jax_available() or benchmark["recommended"] == "numpy"
)
assert memory_of(big) == 500 * comb(16, 3) * 8 and record.peak_bytes >= blocks
assert float(mp_error) < 1e-30 and float(mp_error) < float_error < 1e-3
assert sparse.shape == (120, 90) and memory_of(sparse) < dense_bytes
assert betti_numbers_mod2(2, 6) == [1, 0, 0, 0, 0, 0, 0, 0, 0]
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - None beyond the counting $\binom{n}{k}$ of minors and the ball property behind the Betti numbers
#   [GalashinKarpLam2022].
#
# **Exact computations**
#
# - The exact minors and classifications used as the reference for the float kernels.
# - Seeded parallel maps return the serial results, in order.
# - The mod-2 homology of $\mathrm{Gr}_{\ge 0}(2, 6)$, with $473$ cells, from sparse matrices.
#
# **Numerical evidence**
#
# - On 400 samples the batched kernel is faster than a loop, which is faster than exact arithmetic, and
#   agrees with exact minors to rounding error relative to the largest minor of each matrix; relative to the minor
#   itself the worst error is many orders of magnitude larger (`numeric`).
# - The fitted scaling exponent of the batched kernel for $k = 3$ is close to the exponent of the count of minors over
#   the same range, about $3.3$ (timings are `numeric` and machine dependent).
#
# **Limitations**
#
# - Float kernels cannot decide positivity near the boundary; they are screens.
# - JAX was measured only if installed. Nothing here was run on a GPU.
# - The process backend relies on `fork`; on platforms without it the map falls back to serial execution.

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["GalashinKarpLam2022"])))

# %% [markdown]
# ---
# Previous: [19 · Algebraic and numerical methods](19_algebraic_numerical_geometry.ipynb) ·
# Next: [21 · Research data mining and pattern discovery](21_research_pattern_discovery.ipynb)
