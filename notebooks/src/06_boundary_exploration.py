# %% [markdown]
# # 06 · Geometric boundary exploration
#
# **Objectives**
#
# - Describe the faces of the cyclic polytope, the $k = 1$ amplituhedron, by Gale's evenness condition.
# - Find the boundary of the amplituhedron for $k \ge 2$: facet brackets and the positroid cells that map onto facets.
# - Compute the dimension of the image of every positroid cell.
# - Stratify the boundary, with a status that says honestly how each stratification was obtained.
# - Follow brackets through collinear and soft degenerations of the external data.
#
# **Prerequisites.** Notebooks 01 to 05.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
from collections import Counter
from fractions import Fraction

from IPython.display import Markdown, display

from amplituhedron.core import AmplituhedronParams, Status
from amplituhedron.grassmannian import sample_positive
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import (
    boundary_brackets,
    boundary_samples,
    cells_by_image_dimension,
    collinear_limit,
    degeneration_report,
    euler_characteristic,
    f_vector,
    facet_incidence,
    facet_labels,
    gale_facets,
    grassmannian_strata,
    hull_matches_gale,
    is_boundary_cell,
    is_neighborly,
    membership_report,
    moment_curve_data,
    polytope_strata,
    soft_limit,
    standard_data,
    strata_report,
    vanishing_facets,
    vanishing_orders,
)
from amplituhedron.viz import (
    plot_boundary_brackets,
    plot_cyclic_polytope_3d,
    plot_f_vector,
    plot_m4_projection,
)

# %% [markdown]
# ## 1. Faces of the cyclic polytope
#
# For $k = 1$ the amplituhedron $\mathcal{A}_{n,1,m}$ is the convex hull of $n$ points on the moment curve in
# $\mathbb{P}^m$: the **cyclic polytope** $C(n, m)$. Its facets are known in closed form. By **Gale's evenness
# condition** [Gale1963], an $m$-subset $S$ of the vertices spans a facet exactly when every two vertices outside $S$
# are separated by an even number of elements of $S$.

# %%
display(
    Markdown(
        f"$C(6,3)$: f-vector ${f_vector(6, 3)}$; $C(7,4)$: f-vector ${f_vector(7, 4)}$, neighborly: {is_neighborly(7, 4)}"
    )
)
gale_facets(6, 3)

# %% [markdown]
# $C(7, 4)$ is **neighborly**: every pair of vertices is joined by an edge, $\binom{7}{2} = 21$ edges, although the
# polytope is not a simplex. This cannot happen in three dimensions.
#
# The combinatorial answer can be checked against a numerical convex hull of actual points. The hull is floating point
# (`numeric`); the agreement of its facets with Gale's list is a discrete comparison.

# %%
Z_polytope = moment_curve_data(range(1, 7), 4)
fig = plot_cyclic_polytope_3d(moment_curve_data([Fraction(j, 4) for j in range(-5, 7, 2)], 4))
hull_matches_gale(Z_polytope)

# %% [markdown]
# A four-dimensional cyclic polytope can only be drawn as a shadow, and the plot says so.

# %%
fig = plot_m4_projection(moment_curve_data([Fraction(j, 3) for j in range(-3, 4)], 5))

# %% [markdown]
# ## 2. Facet brackets for $k \ge 2$
#
# For $k \ge 2$ the amplituhedron is not a polytope, but its boundary is still cut out by brackets. For $m = 2$ the
# facets lie on $\langle Y\,i\,i{+}1\rangle = 0$; for $m = 4$ on $\langle Y\,i\,i{+}1\,j\,j{+}1\rangle = 0$.
#
# Which positroid cells map *onto* a facet? `facet_incidence` lists, for each facet bracket, the cells whose image has
# dimension $k m - 1$ and on which the bracket vanishes identically.

# %%
params = AmplituhedronParams(n=5, k=2, m=2)
Z = standard_data(params)
incidence = facet_incidence(2, 5, Z, 2)
facet_labels(5, 2, 2), {labels: len(cells) for labels, cells in incidence.items()}

# %%
facet_cell = incidence[(2, 3)][0]
samples = boundary_samples(facet_cell, Z, 3, seed=1)
Y_boundary = samples["exact_Y"][0]
fig = plot_boundary_brackets(boundary_brackets(Y_boundary, Z, 2))
(
    facet_cell.values,
    facet_cell.dimension(),
    vanishing_facets(facet_cell, Z, 2),
    is_boundary_cell(facet_cell, Z, 2),
)

# %% [markdown]
# A point on a facet has a vanishing boundary bracket, so the *open* sign-flip test reports it as not inside. That is
# correct: the test characterises the interior.

# %%
membership_report(Y_boundary, Z, 2).value["inside"]

# %% [markdown]
# ## 3. Image dimensions of cells
#
# The map $C \mapsto C Z$ restricted to a positroid cell of dimension $d$ has an image of dimension at most
# $\min(d, k m)$. The library computes the dimension as the exact rank of the differential at seeded random points of
# the cell. The rank at a random point is the generic rank with probability one, so the result is labelled as computed
# at random points rather than proved.

# %%
by_image = cells_by_image_dimension(2, 5, Z, 2)
drops = Counter((cell.dimension(), image) for image, cells in by_image.items() for cell in cells)
fig = plot_f_vector([len(by_image[d]) for d in sorted(by_image)])
{pair: count for pair, count in sorted(drops.items()) if pair[0] != pair[1]}

# %% [markdown]
# Read `(cell dimension, image dimension): count`. Most cells map injectively. Some lose dimension: five
# three-dimensional cells have two-dimensional images, and the six cells of dimension $5$ and $6$ are squeezed onto the
# four-dimensional amplituhedron. The ten four-dimensional cells with four-dimensional images are the candidates for
# pieces of a triangulation (notebook 07).

# %% [markdown]
# ## 4. Strata
#
# A stratification lists the boundaries of every dimension. Three situations, three statuses:
#
# | Case | Method | Status |
# | --- | --- | --- |
# | $k = 1$ | faces of the cyclic polytope, by Gale evenness | `theorem` |
# | $n = k + m$ | $Z$ is invertible, so the amplituhedron is $\mathrm{Gr}_{\ge 0}(k, n)$ and its strata are positroid cells | `exact` |
# | general | images of cells, facet brackets and a two-parent rule | `experimental` |

# %%
polytope = polytope_strata(6, 3, include_interior=True)
cells = grassmannian_strata(2, 4)
(
    {d: len(faces) for d, faces in polytope.items()},
    euler_characteristic(polytope),
    {d: len(c) for d, c in cells.items()},
    euler_characteristic(cells),
)

# %%
reports = {
    "k = 1, n = 6, m = 2": strata_report(1, 6, moment_curve_data(range(1, 7), 3), 2),
    "k = 2, n = 4, m = 2": strata_report(2, 4, moment_curve_data(range(1, 5), 4), 2),
    "k = 2, n = 5, m = 2": strata_report(2, 5, Z, 2),
}
table = ["| case | f-vector (with interior) | Euler characteristic | status |", "| --- | --- | --- | --- |"]
for name, result in reports.items():
    table.append(
        f"| ${name}$ | {result.value['f_vector']} | {result.value['euler_characteristic']} | `{result.status.value}` |"
    )
display(Markdown("\n".join(table)))

# %% [markdown]
# The Euler characteristic is $1$ in each case, as for a ball. For the general case this is evidence that the
# experimental stratification is consistent, and no more than that. Boundaries of the $m = 2$ amplituhedron are studied
# in [Lukowski2019], and software for general boundaries is described in [LukowskiMoerman2021].

# %% [markdown]
# ## 5. Degenerations of the external data
#
# **Collinear limit.** Let $Z_3(t) = Z_2 + t\,(Z_3 - Z_2)$ and keep $C$ fixed. As $t \to 0$ the bracket
# $\langle Y\,2\,3\rangle$ vanishes linearly, because $\langle Y\,2\,Z_3(t)\rangle = t\,\langle Y\,2\,3\rangle$, and the
# other facet brackets stay finite.

# %%
C = sample_positive(2, 5, "bridge", seed=1).matrix
ts = [Fraction(1, 10**j) for j in range(1, 5)]


def collinear(t):
    """External data with Z_3 sliding towards Z_2."""
    return collinear_limit(Z, 2, t)


def soft(t):
    """External data with Z_3 sliding into the span of its neighbours."""
    return soft_limit(Z, 3, t)


collinear_report = degeneration_report(collinear, ts, C, 2)
display(
    Markdown(
        f"**Status: {collinear_report.status.value}.** positive along the family: {collinear_report.value['positive_along_family']}"
    )
)
collinear_report.value["orders"], [str(value) for value in collinear_report.value["brackets"][(2, 3)]]

# %% [markdown]
# The values of the brackets along the family are exact. The vanishing *orders* are estimated from the scaling of those
# values over finitely many $t$, so the report as a whole is `numeric`.
#
# **Soft limit.** Let $Z_3(t) = Z_2 + Z_4 + t\,Z_3$: particle $3$ slides into the span of its neighbours. No facet
# bracket of this $Y$ vanishes, yet the data degenerates, since every minor containing $2, 3, 4$ tends to zero.

# %%
vanishing_orders(soft, ts, C, 2)

# %% [markdown]
# ## Validation

# %%
assert f_vector(6, 3) == [6, 12, 8] and f_vector(7, 4) == [7, 21, 28, 14]
assert len(gale_facets(6, 3)) == 8 and is_neighborly(7, 4)
assert sum((-1) ** d * count for d, count in enumerate(f_vector(6, 3))) == 2, (
    "Euler's formula for a 3-polytope"
)
assert hull_matches_gale(Z_polytope)
assert facet_labels(5, 2, 2) == [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]
assert all(len(cells_on_facet) == 5 for cells_on_facet in incidence.values())
assert vanishing_facets(facet_cell, Z, 2) == [(2, 3)] and is_boundary_cell(facet_cell, Z, 2)
assert boundary_brackets(Y_boundary, Z, 2)[(2, 3)] == 0
assert not membership_report(Y_boundary, Z, 2).value["inside"]
assert sum(len(found) for found in by_image.values()) == 131, "all cells of Gr(2, 5)"
assert {d: len(found) for d, found in by_image.items()} == {0: 10, 1: 30, 2: 45, 3: 30, 4: 16}
assert drops[(4, 4)] == 10 and drops[(6, 4)] == 1 and drops[(3, 2)] == 5
assert euler_characteristic(polytope) == 1 and euler_characteristic(cells) == 1
statuses = [result.status for result in reports.values()]
assert statuses == [Status.THEOREM, Status.EXACT, Status.EXPERIMENTAL]
assert reports["k = 2, n = 4, m = 2"].value["f_vector"] == [6, 12, 10, 4, 1]
assert all(result.value["euler_characteristic"] == 1 for result in reports.values())
assert collinear_report.value["orders"] == {(1, 2): 0, (2, 3): 1, (3, 4): 0, (4, 5): 0, (5, 1): 0}
values_23 = collinear_report.value["brackets"][(2, 3)]
assert all(b * 10 == a for a, b in zip(values_23, values_23[1:], strict=False)), "exactly linear in t"
assert set(vanishing_orders(soft, ts, C, 2).values()) == {0}
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Gale's evenness condition for the facets of cyclic polytopes, and their neighborliness [Gale1963].
# - For $n = k + m$ the amplituhedron is the positive Grassmannian, whose cells are indexed as in [Postnikov2006] and
#   whose closure is a ball [GalashinKarpLam2022].
#
# **Exact computations**
#
# - Facet incidences, vanishing brackets and bracket values along both degenerations.
# - Image dimensions are exact ranks at seeded random points of each cell: $131$ cells of $\mathrm{Gr}_{\ge 0}(2, 5)$,
#   of which $16$ have four-dimensional images.
#
# **Numerical evidence**
#
# - The convex hull of six points on the moment curve has the facets predicted by Gale evenness (`numeric` hull).
# - Vanishing orders in the collinear limit, estimated from four values of $t$: order $1$ for
#   $\langle Y\,2\,3\rangle$, order $0$ for the others (`numeric`).
#
# **Open questions**
#
# - The stratification of $\mathcal{A}_{5,2,2}$ found here, with f-vector $[10, 20, 15, 5, 1]$ and Euler
#   characteristic $1$, is `experimental`: it comes from images of cells at sampled points and a heuristic incidence
#   rule. Compare [Lukowski2019] before relying on it.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            ["Gale1963", "Postnikov2006", "GalashinKarpLam2022", "Lukowski2019", "LukowskiMoerman2021"]
        )
    )
)

# %% [markdown]
# ---
# Previous: [05 · The amplituhedron map](05_amplituhedron_mapping.ipynb) ·
# Next: [07 · Triangulations and cell decompositions](07_triangulation_cells.ipynb)
