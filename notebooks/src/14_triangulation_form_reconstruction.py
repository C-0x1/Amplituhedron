# %% [markdown]
# # 14 · Triangulations and canonical form reconstruction
#
# **Objectives**
#
# - Rebuild a canonical function from different triangulations and confirm that the result does not depend on the choice.
# - Read the six-term identity of R-invariants as the equality of the two triangulations of $C(6, 4)$.
# - Reconstruct the $m = 2$ function for $k = 2$ from kermit cells, with an independent Jacobian check of each cell.
# - Push a $d\log$ form forward through the amplituhedron map (experimental).
# - Detect a collection of cells that overlaps, by three different tests.
#
# **Prerequisites.** Notebooks 07, 08 and 09.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
from fractions import Fraction

from IPython.display import Markdown, display

from amplituhedron.core import AmplituhedronParams, DegeneracyError, Status
from amplituhedron.forms import (
    agrees_with_m2_cell,
    agrees_with_simplex,
    bcfw_m4,
    canonical_function,
    cell_function_at,
    fan,
    is_triangulation_of_cyclic,
    m2_cell_function,
    omega_k1,
    omega_m2,
    omega_m2_jacobian,
    simplex_function,
)
from amplituhedron.grassmannian import sample_positive, to_chart
from amplituhedron.physics import nmhv_tree, r_invariant, six_term_identity
from amplituhedron.positroids import bridge_matrix
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import (
    Tiling,
    contains_point,
    image_point,
    in_kermit_cell,
    kermit_affine,
    kermit_cells,
    kermit_tiling,
    moment_curve_data,
    standard_data,
    validate_tiling,
)
from amplituhedron.viz import plot_polygon, plot_triangulation

# %% [markdown]
# ## 1. Fan and BCFW triangulations of $C(n, 4)$
#
# A triangulation of the cyclic polytope $C(n, m)$ is a set of simplices on its vertices that cover it without
# overlap. Two families are available:
#
# - the **fan** from a vertex $r$: join $r$ to every facet that does not contain it;
# - the **BCFW** triangulation for $m = 4$: the simplices $(1, i, i{+}1, j, j{+}1)$, the terms of the BCFW recursion
#   for the NMHV tree (notebook 09).
#
# By Gale's evenness condition the facets of $C(n, 4)$ not containing vertex $1$ are the sets
# $\{i, i{+}1, j, j{+}1\}$, so the BCFW triangulation *is* the fan from vertex $1$. Fans from other vertices are its
# cyclic rotations and are different sets of simplices.

# %%
bcfw = bcfw_m4(7)
fans = {ref: fan(7, 4, ref) for ref in range(1, 8)}
valid = {ref: is_triangulation_of_cyclic(simplices, 7, 4) for ref, simplices in fans.items()}
bcfw, bcfw == fans[1], len({tuple(simplices) for simplices in fans.values()}), all(valid.values())

# %% [markdown]
# `is_triangulation_of_cyclic` is a combinatorial test: every ridge must be shared by exactly two simplices or lie on a
# facet of the polytope, and every facet must occur. It needs no coordinates. Dropping one simplex fails it.

# %%
is_triangulation_of_cyclic(bcfw[:-1], 7, 4)

# %% [markdown]
# All seven triangulations give the same canonical function at an interior point, as exact rational numbers, and the
# value equals the NMHV tree.

# %%
Z7 = moment_curve_data(range(1, 8), 5)
Y7 = image_point([[1, 2, 3, 1, 2, 3, 1]], Z7).value
values = {ref: canonical_function(Y7, Z7, simplices) for ref, simplices in fans.items()}
len(set(values.values())), values[1] == nmhv_tree(Y7, Z7), float(values[1])

# %% [markdown]
# ## 2. The six-term identity
#
# $C(6, 4)$ has exactly two triangulations, each with three simplices. Writing $[\hat a]$ for the simplex on all six
# vertices except $a$, they are $\{[\hat 1], [\hat 3], [\hat 5]\}$ and $\{[\hat 2], [\hat 4], [\hat 6]\}$. Equality of
# the two canonical functions is the **six-term identity** of R-invariants,
#
# $$[\hat 1] - [\hat 2] + [\hat 3] - [\hat 4] + [\hat 5] - [\hat 6] = 0 .$$
#
# In physics it expresses that the BCFW representations obtained from different shifts agree; it is the mechanism
# behind the cancellation of spurious poles [Hodges2013], [ArkaniHamedTrnka2014].

# %%
labels = (1, 2, 3, 4, 5, 6)
odd_drop = [tuple(b for b in labels if b != a) for a in (1, 3, 5)]
even_drop = [tuple(b for b in labels if b != a) for a in (2, 4, 6)]
Z6 = moment_curve_data(range(1, 7), 5)
Y6 = image_point([[1, 2, 3, 1, 2, 3]], Z6).value
left, right = canonical_function(Y6, Z6, odd_drop), canonical_function(Y6, Z6, even_drop)
(
    is_triangulation_of_cyclic(odd_drop, 6, 4),
    is_triangulation_of_cyclic(even_drop, 6, 4),
    left == right,
    six_term_identity(Y6, Z6, labels),
    [str(r_invariant(Y6, Z6, *simplex)) for simplex in odd_drop],
)

# %% [markdown]
# A cautionary example. Individual terms have poles that the sum does not. A point can lie exactly on such a spurious
# hyperplane even when it is a perfectly ordinary interior point: the image of $C = (1, \tfrac83, \tfrac13, \tfrac12, 5,
# \tfrac23)$ has $\langle Y\,2\,3\,4\,6\rangle = 0$, because $c_1 \langle 1\,2\,3\,4\,6\rangle = c_5 \langle 2\,3\,4\,5\,6\rangle$
# for this data. One triangulation cannot be evaluated there; the function itself is finite, and `omega_k1` finds a
# triangulation that avoids the pole.

# %%
Y_unlucky = image_point([[1, Fraction(8, 3), Fraction(1, 3), Fraction(1, 2), 5, Fraction(2, 3)]], Z6).value
try:
    canonical_function(Y_unlucky, Z6, odd_drop)
    unlucky = "evaluated"
except DegeneracyError as error:
    unlucky = str(error)
unlucky, omega_k1(Y_unlucky, Z6).value == canonical_function(Y_unlucky, Z6, even_drop)

# %% [markdown]
# ## 3. Kermit cells and the Jacobian cross-check
#
# For $m = 2$, $k = 2$ the function is reconstructed from the $\binom{n-2}{2}$ kermit cells (notebook 07). Each cell
# form is $\prod_r d\log x_r\,d\log y_r$ in the positive coordinates of the cell. Two evaluations of every cell are
# compared: a closed formula in brackets, and the Jacobian determinant of the coordinates with respect to the chart
# $Y = [\mathrm{Id} \mid y]$, computed symbolically.

# %%
params = AmplituhedronParams(n=6, k=2, m=2)
Z2 = standard_data(params)
Y2 = image_point(sample_positive(2, 6, "wide", seed=3).matrix, Z2).value
Y2_chart = to_chart(Y2, (1, 2))
rows = [
    "| cell | contains $Y$ | closed formula | Jacobian | agree up to sign |",
    "| --- | --- | --- | --- | --- |",
]
cell_values = {}
for cell in kermit_cells(6, 2):
    closed, jacobian = m2_cell_function(Y2_chart, Z2, cell), omega_m2_jacobian(Y2_chart, Z2, cell)
    cell_values[cell] = (closed, jacobian)
    rows.append(
        f"| {cell} | {in_kermit_cell(Y2, Z2, cell)} | {float(closed):.4e} | {float(jacobian):.4e} | {abs(closed) == abs(jacobian)} |"
    )
display(Markdown("\n".join(rows)))

# %%
total = omega_m2(Y2_chart, Z2)
display(Markdown(f"**Status: {total.status.value}.** sum over the six cells = {float(total.value):.6e}"))
total.value == sum(closed for closed, _jacobian in cell_values.values()), total.value > 0

# %% [markdown]
# Only one cell contains $Y$, yet all six contribute, with both signs: each cell function is a rational function on
# the whole space, and it is their sum that is positive inside the amplituhedron.

# %% [markdown]
# ## 4. Pushforward (experimental)
#
# The canonical form of a positroid cell is $\prod_i d\log \alpha_i$ in its bridge coordinates. If the cell maps
# injectively onto its image, the canonical form of the image is the **pushforward** of this form: divide by the
# Jacobian of $\alpha \mapsto Y$. The library evaluates this pointwise, with an exact Jacobian, and labels the module
# `experimental` because injectivity of the cell map is assumed and only one preimage is used.

# %%
polygon = moment_curve_data([-2, -1, 0, 1, 2], 3)
simplex_ok = agrees_with_simplex(polygon, (1, 3, 4), [Fraction(2), Fraction(3)])
kermit_ok = agrees_with_m2_cell(Z2, (2, 4), [2, 3], [5, 7])
simplex_ok, kermit_ok

# %%
pushed = {}
for cell, alphas in (
    ((2, 4), [Fraction(2), Fraction(3), Fraction(5), Fraction(7)]),
    ((3, 5), [Fraction(1, 2), Fraction(3), Fraction(2), Fraction(1, 7)]),
):
    positroid = kermit_affine(cell, 6)
    image = to_chart(image_point(bridge_matrix(positroid, alphas), Z2).value, (1, 2))
    pushed[cell] = (cell_function_at(positroid, Z2, alphas), m2_cell_function(image, Z2, cell))
{cell: (str(a), str(b)) for cell, (a, b) in pushed.items()}

# %% [markdown]
# The pushforward from bridge coordinates and the closed kermit formula agree up to the orientation sign, at the chart
# representative. They use different coordinates on the same cell, so this is a genuine consistency check, though not
# a proof that the pushforward is the canonical form.

# %% [markdown]
# ## 5. Overlap detection
#
# What goes wrong when the cells are not a triangulation? Take the fan of the pentagon and add the triangle
# $(2, 3, 4)$, which overlaps it. Three independent tests notice.

# %%
good = [(1, 2, 3), (1, 3, 4), (1, 4, 5)]
bad = [*good, (2, 3, 4)]
Y_test = [[1, Fraction(-1, 2), Fraction(3, 4)]]
fig = plot_triangulation(good, 5)
fig = plot_polygon(polygon, Y=Y_test, triangulation=good)
containing = [simplex for simplex in bad if contains_point(Y_test, [polygon[i - 1] for i in simplex])]
(
    {"combinatorial test": (is_triangulation_of_cyclic(good, 5, 2), is_triangulation_of_cyclic(bad, 5, 2))},
    {"simplices containing Y": containing},
    {
        "sum of forms": (
            str(canonical_function(Y_test, polygon, good)),
            str(canonical_function(Y_test, polygon, bad)),
        )
    },
)

# %% [markdown]
# The third test is the subtle one: a wrong collection of cells still returns a number. Nothing in the value
# $\tfrac{43904}{1105}$ says that it is wrong. Only a second triangulation, or the membership count, reveals it.
#
# For $k = 2$ the sampling validator of notebook 07 plays the same role. A tiling with one cell listed twice has full
# coverage and a positive overlap rate.

# %%
tiling = kermit_tiling(6, 2)
doubled = Tiling(
    cells=(*tiling.cells, tiling.cells[2]),
    params=params,
    name="kermit with one cell twice",
    keys=(*tiling.keys, tiling.keys[2]),
    locate=tiling.locate,
)
honest = validate_tiling(tiling, Z2, samples=200, seed=1)
faulty = validate_tiling(doubled, Z2, samples=200, seed=1)
(
    (honest.value["coverage"], honest.value["overlaps"]),
    (faulty.value["coverage"], faulty.value["overlaps"]),
    faulty.status.value,
)

# %% [markdown]
# ## Validation

# %%
assert bcfw == fans[1] and len(bcfw) == 6 and all(valid.values())
assert len({tuple(simplices) for simplices in fans.values()}) == 7
assert not is_triangulation_of_cyclic(bcfw[:-1], 7, 4)
assert len(set(values.values())) == 1 and values[1] == nmhv_tree(Y7, Z7) and values[1] > 0
assert is_triangulation_of_cyclic(odd_drop, 6, 4) and is_triangulation_of_cyclic(even_drop, 6, 4)
assert left == right and six_term_identity(Y6, Z6, labels) == 0
assert left == sum(simplex_function(Y6, Z6, simplex) for simplex in odd_drop)
assert unlucky.startswith("Y lies on") and omega_k1(Y_unlucky, Z6).value > 0
assert all(abs(closed) == abs(jacobian) for closed, jacobian in cell_values.values())
assert sum(in_kermit_cell(Y2, Z2, cell) for cell in kermit_cells(6, 2)) == 1
assert total.status is Status.THEOREM and total.value == sum(closed for closed, _ in cell_values.values()) > 0
assert simplex_ok and kermit_ok
assert all(abs(a) == abs(b) for a, b in pushed.values())
assert is_triangulation_of_cyclic(good, 5, 2) and not is_triangulation_of_cyclic(bad, 5, 2)
assert containing == [(1, 2, 3), (2, 3, 4)]
assert canonical_function(Y_test, polygon, good) == canonical_function(Y_test, polygon)
assert canonical_function(Y_test, polygon, bad) != canonical_function(Y_test, polygon)
assert honest.value["overlaps"] == 0.0 and faulty.value["overlaps"] > 0.2 and faulty.value["coverage"] == 1.0
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Gale evenness for the facets of $C(n, 4)$ [Gale1963], so that the BCFW simplices form the fan from vertex $1$.
# - Triangulation independence of canonical forms [ArkaniHamedBaiLam2017].
# - The kermit triangulation of the $m = 2$ amplituhedron [ParisiShermanBennettWilliams2023].
#
# **Exact computations**
#
# - Seven triangulations of $C(7, 4)$ give one value, equal to the seven-point NMHV tree.
# - The two triangulations of $C(6, 4)$ agree: the six-term identity.
# - Each of the six kermit cell functions agrees with its Jacobian evaluation, and their sum is positive at the
#   sampled interior point.
#
# **Numerical evidence**
#
# - Sampling validation: no overlap in 200 points for the kermit tiling, and a positive overlap rate once a cell is
#   repeated (`numeric`).
#
# **Experimental results**
#
# - The pushforward of the $d\log$ form from bridge coordinates agrees, up to sign, with the simplex function and with
#   the kermit cell formula at the points tested (`experimental`).
#
# **Open questions**
#
# - Whether the pushforward of the canonical form of the positive Grassmannian is the canonical form of the
#   amplituhedron in general. The statement is expected and is not proved for $m = 4$, $k \ge 2$; see
#   [MohammadiMoninParisi2021] for a fibre-based approach.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "Gale1963",
                "ArkaniHamedBaiLam2017",
                "ArkaniHamedTrnka2014",
                "Hodges2013",
                "ParisiShermanBennettWilliams2023",
                "MohammadiMoninParisi2021",
            ]
        )
    )
)

# %% [markdown]
# ---
# Previous: [13 · Advanced positive geometry and boundary stratification](13_advanced_positive_geometry.ipynb) ·
# Next: [15 · Momentum twistors and scattering kinematics](15_momentum_twistors_kinematics.ipynb)
