# %% [markdown]
# # 10 · Numerical validation and experiments
#
# **Objectives**
#
# - Measure the error of a floating-point computation against the exact answer, on a matrix family built to be hard.
# - Let the working precision adapt until the answer is stable.
# - Use condition numbers to predict where floats fail, and interval arithmetic to certify signs.
# - Cross-validate independent algorithms for the same task.
# - Run a parameter sweep that anyone can reproduce bit for bit.
#
# **Prerequisites.** Notebooks 02 and 03.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. This notebook is about the difference between the middle four.

# %%
# %matplotlib inline
from fractions import Fraction
from math import lcm

import numpy as np
from IPython.display import Markdown, display

from amplituhedron.core import Status, det
from amplituhedron.experiments import ExperimentConfig, grid, run_sweep, sweep_table, verify_reproducible
from amplituhedron.grassmannian import sample_positive
from amplituhedron.numerical import (
    adaptive_det,
    certified_sign,
    certify_with_intervals,
    condition_number,
    conditioning_report,
    cross_validate,
    det_mp,
    error_versus_digits,
    interval_det,
    methods,
    precision_needed,
    stability_curve,
    summarize_sweep,
    to_intervals,
)
from amplituhedron.positroids import enumerate_cells
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import moment_curve_data
from amplituhedron.viz import plot_convergence, plot_sweep

# %% [markdown]
# ## 1. A precision sweep on Hilbert matrices
#
# The Hilbert matrix $H_n = \bigl(\tfrac{1}{i + j - 1}\bigr)_{i,j \le n}$ is the classical ill-conditioned example. It is
# also a Cauchy matrix, hence totally positive (notebook 02): a matrix whose every minor is positive and whose
# determinant floating point still gets wrong. Its determinant is a tiny rational number that the library computes
# exactly, so the error of any approximate method is known exactly.


# %%
def hilbert(n):
    """The n x n Hilbert matrix with exact rational entries."""
    return [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]


exact_10 = det(hilbert(10))
rows = error_versus_digits(
    lambda: det(hilbert(10)), lambda digits: det_mp(hilbert(10), digits), [10, 15, 20, 30, 40, 60]
)
fig = plot_convergence(rows)
(
    float(exact_10),
    [(row["digits"], f"{row['rel_error']:.1e}") for row in rows],
    summarize_sweep(rows)["decreasing"],
)

# %% [markdown]
# With $10$ digits the answer has no correct digit at all; about $13$ digits are lost to cancellation. Double
# precision carries about $16$, so `float64` is close to failing at $n = 10$ and fails at $n = 12$:

# %%
float_det = float(np.linalg.det(np.array(hilbert(12), dtype=float)))
exact_12 = det(hilbert(12))
float_relative_error = abs(float_det - float(exact_12)) / float(exact_12)
float_det, float(exact_12), float_relative_error

# %% [markdown]
# ## 2. Adaptive precision
#
# When no exact answer is available, the standard defence is to double the working precision until two successive
# results agree to the digits requested. The result is labelled `numeric`: agreement of two evaluations is strong
# evidence, and it is not a proof.

# %%
adaptive = adaptive_det(hilbert(10), target_digits=15)
display(
    Markdown(
        f"**Status: {adaptive.status.value}.** precisions tried: {adaptive.provenance.details['precisions']}; agreement: {adaptive.provenance.details['agreement_digits']:.1f} digits"
    )
)
needed = {
    n: precision_needed(lambda digits, n=n: det_mp(hilbert(n), digits), target_digits=15)
    for n in (4, 8, 12, 16)
}
needed

# %% [markdown]
# ## 3. Conditioning
#
# The condition number $\kappa(M) = \|M\|\,\|M^{-1}\|$ bounds how much relative error in the entries is amplified. As a
# rule of thumb, $\log_{10}\kappa$ digits are lost. For Hilbert matrices $\kappa$ grows exponentially.

# %%
conditions = {n: condition_number(hilbert(n)) for n in (4, 6, 8, 10, 12)}
fig = plot_sweep(
    [{"n": n, "log10 condition number": float(np.log10(c))} for n, c in conditions.items()],
    x="n",
    y="log10 condition number",
)
{n: f"{c:.2e}" for n, c in conditions.items()}

# %% [markdown]
# For positivity questions the relevant matrices are the $k \times k$ blocks behind each maximal minor. A sampled
# positive matrix is usually harmless; a matrix close to the boundary is not. Along the family of notebook 03,
# $p_{34} = s \to 0$, the relative error of the float minor grows until the float result carries no information.

# %%
C = sample_positive(2, 6, "bridge", seed=1).matrix
report = conditioning_report(C)
curve = stability_curve(
    lambda s: [[1, 1, 1, 1], [1, 2, 3, 3 + s]], [Fraction(1, 10**j) for j in (0, 4, 8, 12, 16)]
)
(
    report.value["worst_minor"],
    round(report.value["condition"], 2),
    [(str(row["t"]), f"{row['float_max_relative_error']:.1e}") for row in curve],
)

# %% [markdown]
# ## 4. Interval certification
#
# Interval arithmetic replaces each number by an interval that provably contains it. If the enclosure of a determinant
# excludes zero, its sign is **certified** for every matrix within the stated error. If it contains zero, the honest
# answer is *undecided*.

# %%
enclosures = {rel_err: interval_det(to_intervals(hilbert(4), rel_err)) for rel_err in (1e-9, 1e-8, 1e-6)}
{
    rel_err: (certified_sign(enclosure), f"[{float(enclosure.a):.3e}, {float(enclosure.b):.3e}]")
    for rel_err, enclosure in enclosures.items()
}

# %%
certificates = {rel_err: certify_with_intervals(C, rel_err) for rel_err in (1e-6, 1e-2, 0.3)}
[(rel_err, result.value, result.status.value) for rel_err, result in certificates.items()]

# %% [markdown]
# The determinant of $H_4$ is about $1.65 \cdot 10^{-7}$. The enclosure is certified at a relative entry error of
# $10^{-8}$ and gives up at $10^{-6}$. The condition number $\kappa(H_4) \approx 1.6 \cdot 10^4$ suggests the sign is
# actually safe up to errors near $1/\kappa$; interval arithmetic by cofactor expansion treats repeated entries as
# independent and so overestimates. A certificate is sufficient, not necessary: *undecided* never means *negative*.

# %% [markdown]
# ## 5. Cross-validation of independent algorithms
#
# A single implementation can be wrong in a way that its own tests share. The library registers several algorithms for
# the same task and compares all pairs. Agreement between methods that share no code is the strongest check available
# short of a proof.

# %%
scale = lcm(*range(1, 12))
integer_hilbert = [[int(scale * entry) for entry in row] for row in hilbert(6)]
det_check = cross_validate("det", integer_hilbert)
display(
    Markdown(
        f"**Status: {det_check.status.value}** (a float method takes part). Methods: {methods('det')}; agree: {det_check.value['agree']}"
    )
)
{name: str(value) for name, value in det_check.value["values"].items()}

# %% [markdown]
# The exact methods agree exactly. The float method agrees only to its tolerance, which is why the comparison as a whole
# is `numeric`. The same holds for the dimension of a cell below, where one of four methods is a floating-point
# Jacobian rank. When every method is exact, as for the canonical function of the pentagon, so is the comparison:

# %%
cell = enumerate_cells(2, 5)[7]
dimension_check = cross_validate("cell_dimension", cell)
form_check = cross_validate(
    "canonical_function_k1", [[1, Fraction(1, 3), 2]], moment_curve_data([-2, -1, 0, 1, 2], 3)
)
(
    (dimension_check.status.value, dimension_check.value["values"]),
    (form_check.status.value, {name: str(value) for name, value in form_check.value["values"].items()}),
)

# %% [markdown]
# ## 6. A reproducible parameter sweep
#
# An experiment is a configuration: task, parameters, seed, precision. The same configuration gives the same outputs on
# any machine, and a sweep is a list of configurations. Here the task samples totally positive matrices and records
# the smallest maximal minor seen, for several $(k, n)$.

# %%
base = ExperimentConfig(
    "smallest minor of positive samples", "sample_positivity", {"k": 2, "n": 5, "count": 20}, seed=2026
)
sweep = run_sweep(base, grid(k=[2, 3], n=[6, 7, 8]))
table = sweep_table(sweep, ["k", "n", "status", "outputs.counts", "outputs.smallest_minor"])
display(Markdown(f"{len(sweep)} runs, truncated: {sweep.truncated}"))
fig = plot_sweep(
    [
        {
            "n": row["n"],
            "k": row["k"],
            "log10 smallest minor": float(np.log10(float(row["outputs.smallest_minor"]))),
        }
        for row in table
    ],
    x="n",
    y="log10 smallest minor",
    series="k",
)
[
    (
        row["k"],
        row["n"],
        row["outputs.counts"]["totally-positive"],
        f"{float(row['outputs.smallest_minor']):.2e}",
    )
    for row in table
]

# %%
reproducible = verify_reproducible(base, times=2)
rerun = sweep_table(run_sweep(base, grid(k=[2, 3], n=[6, 7, 8])), ["outputs.smallest_minor"])
reproducible, rerun == [{"outputs.smallest_minor": row["outputs.smallest_minor"]} for row in table]

# %% [markdown]
# The smallest minor does not grow with $n$ and falls sharply from $k = 2$ to $k = 3$: samples from this law crowd the
# boundary in the sense of notebook 03. That is a statement about the Cauchy sampling law, not about the positive Grassmannian, and it is
# `experimental`.

# %% [markdown]
# ## Validation

# %%
assert exact_10 == Fraction(1, 46206893947914691316295628839036278726983680000000000)
assert rows[0]["rel_error"] > 0.5 and rows[-1]["rel_error"] < 1e-40 and summarize_sweep(rows)["decreasing"]
assert float_relative_error > 1e-3, "float64 loses the determinant of the 12 x 12 Hilbert matrix"
assert adaptive.status is Status.NUMERIC and abs(float(adaptive.value) / float(exact_10) - 1) < 1e-12
assert needed[4] <= needed[8] <= needed[12] <= needed[16] and needed[16] > needed[4]
assert conditions[12] > 1e15 > conditions[10] > 1e12
assert not report.value["ill_conditioned"]
assert curve[0]["float_max_relative_error"] < 1e-12 and curve[-1]["float_max_relative_error"] == 1.0
signs = {rel_err: certified_sign(enclosure) for rel_err, enclosure in enclosures.items()}
assert signs == {1e-9: "positive", 1e-8: "positive", 1e-6: "undecided"}
assert all(
    float(enclosure.a) <= float(det(hilbert(4))) <= float(enclosure.b) for enclosure in enclosures.values()
)
assert certificates[1e-6].status is Status.CERTIFIED and certificates[0.3].value == "UNDECIDED"
assert det_check.value["agree"] and not det_check.value["failures"]
assert (
    det_check.value["values"]["exact_fraction"]
    == det_check.value["values"]["bareiss"]
    == det(integer_hilbert)
)
assert dimension_check.value["agree"] and set(dimension_check.value["values"].values()) == {cell.dimension()}
assert form_check.status is Status.EXACT and set(form_check.value["values"].values()) == {Fraction(66, 35)}
assert len(sweep) == 6 and not sweep.truncated and all(row["status"] == "done" for row in table)
assert all(row["outputs.counts"]["totally-positive"] == 20 for row in table)
assert reproducible and rerun == [{"outputs.smallest_minor": row["outputs.smallest_minor"]} for row in table]
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Hilbert matrices are Cauchy matrices and therefore totally positive (see [GascaPena1992] for the test by initial
#   minors used in notebook 02).
# - An interval enclosure that excludes zero certifies the sign of every determinant within the stated entry error.
#
# **Exact computations**
#
# - $\det H_{10}$ as a rational number, and the exact error of every approximate evaluation of it.
# - Agreement of two exact determinant algorithms, of three exact dimension formulas, and of six fan triangulations.
#
# **Certified results**
#
# - The sign of $\det H_4$ is certified for relative entry errors up to $10^{-8}$; at $10^{-6}$ the enclosure is
#   undecided.
#
# **Numerical evidence**
#
# - `float64` gets $\det H_{12}$ wrong by more than one part in a thousand; the condition number exceeds $10^{15}$.
# - Precision doubling recovers $\det H_{10}$ to at least $12$ digits (`numeric`).
# - In the sweep, the smallest minor of Cauchy samples is much smaller for $k = 3$ than for $k = 2$ (`experimental`:
#   20 samples per point).
#
# **Open questions**
#
# - How close to the boundary typical points of a *natural* measure on the positive Grassmannian lie is not addressed
#   here: the samplers of this library are not uniform for any canonical measure.

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["GascaPena1992"])))

# %% [markdown]
# ---
# Previous: [09 · Scattering amplitudes](09_scattering_amplitudes.ipynb) ·
# Next: [11 · Interactive visualisation](11_visualization.ipynb)
