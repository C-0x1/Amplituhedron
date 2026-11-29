# %% [markdown]
# # 02 · Grassmannian matrix construction
#
# **Objectives**
#
# - Move between matrix representatives of one point: row operations, charts and transition maps.
# - Build totally positive and totally nonnegative matrices four ways: the moment curve, the Cauchy embedding,
#   Le-diagram networks and bridge coordinates.
# - See where floating point fails and exact arithmetic does not.
# - Sample positive matrices reproducibly, and know what the sampling law is.
#
# **Prerequisites.** Notebook 01.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. Everything computed in this notebook is `exact` unless a cell says otherwise.

# %%
# %matplotlib inline
from fractions import Fraction

from IPython.display import Markdown, display

from amplituhedron.core import rank
from amplituhedron.grassmannian import (
    available_charts,
    cauchy_matrix,
    chart_coordinates,
    classify,
    describe_distribution,
    embed,
    exact_vs_float,
    from_chart,
    maximal_minors,
    minor_correspondence,
    moment_matrix,
    pivot_set,
    same_point,
    sample_many,
    sample_positive,
    to_chart,
    tp_by_initial_minors,
    transition,
    vandermonde_minor,
)
from amplituhedron.positroids import (
    LeDiagram,
    bridge_decomposition,
    bridge_matrix,
    cell_of,
    enumerate_cells,
    le_matrix,
    le_matrix_symbolic,
    le_of_affine,
)
from amplituhedron.research import bibliography_markdown
from amplituhedron.viz import plot_bridge_ladder, plot_le_diagram, plot_matrix, plot_minors_bar

# %% [markdown]
# ## 1. Representatives, rank and charts
#
# A point of $\mathrm{Gr}(k,n)$ is a full-rank $k \times n$ matrix up to row operations. If the columns $I$ are independent,
# row operations bring the identity into those columns; the remaining $k \times (n-k)$ block gives the **chart
# coordinates** on the open set $U_I = \{p_I \ne 0\}$. The charts $U_I$ cover the Grassmannian.

# %%
C = moment_matrix([1, 2, 3, 4, 5], 2)
display(
    Markdown(
        f"rank ${rank(C)}$, pivot columns ${pivot_set(C)}$, in ${len(available_charts(C))}$ of the $10$ charts"
    )
)
to_chart(C, (1, 2))

# %% [markdown]
# A rank-deficient matrix is not a point at all, and a point on a boundary lies in fewer charts.

# %%
rank([[1, 2, 3], [2, 4, 6]]), available_charts([[1, 1, 0, 0], [0, 0, 1, 1]])

# %% [markdown]
# On an overlap $U_I \cap U_J$ the **transition map** converts chart-$I$ coordinates to chart-$J$ coordinates. It is a
# rational map, and the library computes it exactly.

# %%
A_12 = chart_coordinates(C, (1, 2))
A_23 = transition(A_12, (1, 2), (2, 3), 5)
A_12, A_23

# %%
same_point(from_chart(A_12, (1, 2), 5), from_chart(A_23, (2, 3), 5))

# %% [markdown]
# ## 2. The moment curve
#
# For $t_1 < \dots < t_n$ the matrix with columns $(1, t_j, \dots, t_j^{k-1})$ has Vandermonde minors
#
# $$p_I = \prod_{a < b \in I} (t_b - t_a) > 0 ,$$
#
# so it is totally positive. These points form a family with at most $n$ parameters, far smaller than the $k(n-k)$-dimensional
# positive Grassmannian once $k \ge 2$ and $n$ is large.

# %%
ts = [1, 2, 4, 7, 11, 16]
V = moment_matrix(ts, 3)
{
    subset: (str(value), str(vandermonde_minor(ts, subset)))
    for subset, value in list(maximal_minors(V).items())[:5]
}

# %%
fig = plot_matrix(V, title="Moment-curve matrix, k = 3, n = 6")

# %% [markdown]
# ## 3. The Cauchy embedding
#
# A $k \times (n-k)$ matrix $A$ is *totally positive* when every minor of every size is positive. The embedding
# $A \mapsto [\,\mathrm{Id} \mid B\,]$, with signs and row order chosen so that every maximal minor of the result equals
# a minor of $A$, identifies totally positive matrices with the chart $U_{[k]}$ of the totally positive Grassmannian
# [Postnikov2006]. The Cauchy matrix $A_{ij} = 1/(x_i + y_j)$ with increasing positive nodes is totally positive, and by
# the Gasca–Peña criterion it is enough to check its initial minors [GascaPena1992].

# %%
A = cauchy_matrix([1, 2], [1, 2, 3])
E = embed(A)
display(Markdown(f"initial-minor test: `{tp_by_initial_minors(A)}`; embedded matrix: `{classify(E).value}`"))
E

# %% [markdown]
# The correspondence of minors is explicit: the $1 \times 1$ minor $A_{11}$ is the Plücker coordinate on the subset below,
# and the full $2 \times 2$ minor of the first two columns of $A$ is another.

# %%
I_entry = minor_correspondence((1,), (1,), 2)
I_block = minor_correspondence((1, 2), (1, 2), 2)
(
    (I_entry, maximal_minors(E)[I_entry], A[0][0]),
    (I_block, maximal_minors(E)[I_block], A[0][0] * A[1][1] - A[0][1] * A[1][0]),
)

# %% [markdown]
# ## 4. Le-diagram networks
#
# The moment curve and the Cauchy embedding only reach the top cell. Every positroid cell has a parameterisation by
# positive numbers. A **Le-diagram** is a filling of a Young diagram with $0$ and $1$ such that a $0$ never has a $1$
# both above it and to its left. Positive weights on the boxes containing $1$ give a planar network, and its
# boundary-measurement matrix sweeps out exactly one cell, bijectively [Postnikov2006]. The number of ones is the
# dimension of the cell.

# %%
full = LeDiagram(((1, 1, 1), (1, 1, 1)), 5)
le_matrix_symbolic(full)

# %%
D = LeDiagram(((1, 1), (0, 1)), 4)
M = le_matrix(D, {(1, 1): Fraction(2), (1, 2): Fraction(3), (2, 2): Fraction(5)})
cell = cell_of(M)
display(
    Markdown(
        f"`{classify(M).value}`, cell window `{cell.values}`, dimension ${cell.dimension()}$ = number of ones ${D.dimension}$"
    )
)
fig = plot_le_diagram(D)

# %% [markdown]
# ## 5. Bridge coordinates
#
# A second parameterisation builds a cell from a zero-dimensional one by adding **bridges**: each bridge $(a, b)$ adds
# $\alpha$ times one column to another and raises the dimension by one [ArkaniHamedEtAl2016]. The bridge coordinates
# $\alpha_1, \dots, \alpha_d$ are positive and $d$ is the dimension of the cell.

# %%
top = next(cell for cell in enumerate_cells(2, 4) if cell.dimension() == 4)
decomposition = bridge_decomposition(top)
decomposition.bridges

# %%
B = bridge_matrix(top, [1, 2, 3, 4])
fig = plot_bridge_ladder(top)
B, classify(B).value, cell_of(B) == top

# %% [markdown]
# ## 6. Exact versus floating point
#
# Positivity is a statement about signs, and signs of small determinants are where floating point is weakest. The matrix
# below is totally positive with minors of size $10^{-20}$. Rounded to `float64`, its rows become equal and every minor
# evaluates to zero: the float computation cannot tell this interior point from a rank-deficient matrix.

# %%
tiny = Fraction(1, 10**20)
nearly_degenerate = [[1, 1, 1], [1, 1 + tiny, 1 + 2 * tiny]]
comparison = exact_vs_float(nearly_degenerate)
classify(nearly_degenerate).value, comparison

# %% [markdown]
# For well-conditioned matrices the two agree to rounding error, but the error grows with size. The comparison is
# labelled `numeric`: it measures one float computation and proves nothing.

# %%
wide = moment_matrix(range(1, 15), 7)
errors = exact_vs_float(wide)
fig = plot_minors_bar(wide, log=True)
errors["max_rel_error"], len(errors["sign_disagreements"])

# %% [markdown]
# ## 7. Reproducible sampling
#
# `sample_positive(k, n, method, seed)` returns the matrix together with the method, the parameters that produced it and
# the seed. The same seed gives the same exact matrix on every machine. No sampling law here is uniform for any canonical
# measure, and each method says so.

# %%
for method in ("cauchy", "moment", "bridge", "wide"):
    display(Markdown(f"- **{method}**: {describe_distribution(method)}"))

# %%
sample = sample_positive(2, 5, "bridge", seed=7)
sample.method, sample.seed, sample.parameters

# %%
batch = sample_many(3, 7, 5, "wide", seed=2026)
[classify(item.matrix).value for item in batch]

# %% [markdown]
# ## Validation

# %%
assert rank(C) == 2 and pivot_set(C) == (1, 2) and len(available_charts(C)) == 10
assert available_charts([[1, 1, 0, 0], [0, 0, 1, 1]]) == [(1, 3), (1, 4), (2, 3), (2, 4)]
assert chart_coordinates(C, (2, 3)) == A_23, "transition agrees with direct chart coordinates"
assert same_point(C, from_chart(A_23, (2, 3), 5))
assert all(value == vandermonde_minor(ts, subset) for subset, value in maximal_minors(V).items())
assert classify(V).value == "totally-positive"
assert tp_by_initial_minors(A) and classify(E).value == "totally-positive"
assert maximal_minors(E)[I_entry] == A[0][0] == Fraction(1, 2)
assert maximal_minors(E)[I_block] == Fraction(1, 72)
assert classify(M).value == "totally-nonnegative" and cell.dimension() == D.dimension == 3
assert le_of_affine(cell) == D, "the Le-network matrix lies in the cell of its diagram"
assert len(decomposition.bridges) == top.dimension() == 4
assert classify(B).value == "totally-positive" and cell_of(B) == top
assert classify(nearly_degenerate).value == "totally-positive"
assert comparison["sign_disagreements"] == [(1, 2), (1, 3), (2, 3)]
assert errors["sign_disagreements"] == [] and errors["max_rel_error"] < 1e-6
assert sample.matrix == sample_positive(2, 5, "bridge", seed=7).matrix
assert [item.matrix for item in batch] == [item.matrix for item in sample_many(3, 7, 5, "wide", seed=2026)]
assert all(classify(item.matrix).value == "totally-positive" for item in batch)
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Le-diagram networks and their boundary measurements parameterise each positroid cell bijectively [Postnikov2006].
# - Total positivity of a matrix is equivalent to positivity of its initial minors [GascaPena1992].
# - Bridge decompositions give positive coordinates on every cell [ArkaniHamedEtAl2016].
#
# **Exact computations**
#
# - Chart coordinates, transition maps, Vandermonde minors and every cell identification above.
# - The nearly degenerate matrix is totally positive, with all three minors equal to $10^{-20}$ or $2 \cdot 10^{-20}$.
#
# **Numerical evidence**
#
# - `float64` loses the sign of all three minors of the nearly degenerate matrix (`numeric`).
# - For the $7 \times 14$ moment matrix the largest relative error of a float minor is below $10^{-6}$, with no sign
#   disagreement in this instance (`numeric`).
#
# **Open questions**
#
# - No sampler here is uniform for a canonical measure on the positive Grassmannian. Statistics over samples, in later
#   notebooks, depend on the sampling law and are labelled `experimental`.

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["Postnikov2006", "GascaPena1992", "ArkaniHamedEtAl2016"])))

# %% [markdown]
# ---
# Previous: [01 · Mathematical foundations](01_mathematical_foundations.ipynb) ·
# Next: [03 · Positivity and minor verification](03_positivity_verification.ipynb)
