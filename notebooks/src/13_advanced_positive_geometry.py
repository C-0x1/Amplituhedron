# %% [markdown]
# # 13 · Advanced positive geometry and boundary stratification
#
# **Objectives**
#
# - Compute codimension-one boundaries of positroid cells by two independent rules, and the incidences between cells.
# - Relate three facts: Euler characteristic $1$, the Eulerian property, and the diamond property.
# - Build the boundary matrices of the cell complex over $\mathbb{F}_2$ and compute its homology.
# - See the same structure in canonical forms: residues are the boundary operator, and signs are orientations.
# - Collect the orientation conventions used across the library in one place.
#
# **Prerequisites.** Notebooks 06, 07 and 08.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
from fractions import Fraction

import numpy as np
import sympy as sp
from IPython.display import Markdown, display

from amplituhedron.core import AmplituhedronParams
from amplituhedron.forms import (
    canonical_function,
    orthant_form,
    polygon_edge_residue,
    pullback,
    simplex_function,
    validate_polygon_form,
)
from amplituhedron.grassmannian import sample_positive
from amplituhedron.hpc import betti_numbers_mod2, boundary_matrix, boundary_squared_is_zero, incidence_density
from amplituhedron.positroids import (
    boundaries_by_matroids,
    boundary_cells,
    cells_of_dimension,
    closure_poset,
    coboundary_cells,
    diamond_property,
    enumerate_cells,
    euler_characteristic,
    f_vector,
    interval,
    is_eulerian,
    is_in_closure,
    mobius,
    rank_generating_polynomial,
)
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import bracket, image_point, moment_curve_data, standard_data
from amplituhedron.viz import plot_interval, plot_matrix, plot_residue_structure

# %% [markdown]
# ## 1. Codimension and incidence
#
# A cell $g$ is a **codimension-one boundary** of $f$ when $g \subset \overline{f}$ and $\dim g = \dim f - 1$. The
# library computes these in two ways that share no code:
#
# - the **affine Bruhat rule**: $g$ is obtained from the bounded affine permutation $f$ by a transposition that lowers
#   the dimension by exactly one [KnutsonLamSpeyer2013];
# - **matroid containment**: the positroid of $g$ is contained in that of $f$, the bases that survive on the boundary.

# %%
all_cells = enumerate_cells(2, 4)
top = all_cells[0]
cell = cells_of_dimension(2, 4, 3)[0]
by_bruhat = sorted(boundary_cells(cell))
by_matroid = sorted(boundaries_by_matroids(cell, all_cells))
cell.values, [g.values for g in by_bruhat], by_bruhat == by_matroid

# %% [markdown]
# Incidence goes both ways: a point cell lies on several edges, and closure is transitive.

# %%
point = cells_of_dimension(2, 4, 0)[0]
P = closure_poset(2, 4)
between = interval(P, top, point)
fig = plot_interval(P, top, point)
len(coboundary_cells(point, all_cells)), is_in_closure(point, top), len(between)

# %% [markdown]
# ## 2. Euler characteristic, Eulerian and diamond properties
#
# Three statements of increasing strength hold for the closure poset.
#
# 1. **Euler characteristic.** $\sum_d (-1)^d f_d = 1$: the generating polynomial $\sum q^{\dim}$ equals $1$ at
#    $q = -1$. This is forced by $\mathrm{Gr}_{\ge 0}(k, n)$ being a ball [GalashinKarpLam2022].
# 2. **Diamond property.** Every interval of length two has exactly two middle elements.
# 3. **Eulerian.** The Möbius function of every interval $[g, f]$ is $(-1)^{\dim f - \dim g}$, a theorem of L. Williams
#    (*Shelling totally nonnegative flag varieties*, 2007). Each closed interval then has Euler characteristic zero,
#    as the face poset of a sphere would.

# %%
q = sp.Symbol("q")
polynomial = rank_generating_polynomial(P)
moebius = {d: {mobius(P, top, g) for g in cells_of_dimension(2, 4, d)} for d in range(4)}
polynomial, polynomial.subs(q, -1), diamond_property(P), is_eulerian(P), moebius

# %%
{(k, n): (f_vector(k, n), euler_characteristic(k, n)) for (k, n) in ((1, 4), (2, 4), (2, 5))}

# %% [markdown]
# ## 3. Boundary matrices over $\mathbb{F}_2$
#
# Let $\partial_d$ be the matrix whose entry $(g, f)$ is $1$ when $g$ is a codimension-one boundary of the
# $d$-dimensional cell $f$. Over the integers, the entry $(h, f)$ of $\partial_{d-1}\partial_d$ counts the cells between
# $h$ and $f$. By the diamond property that count is $0$ or $2$, so
#
# $$\partial_{d-1}\,\partial_d \equiv 0 \pmod 2 .$$
#
# The diamond property is exactly what makes the cells a chain complex over $\mathbb{F}_2$, with no signs to choose.

# %%
matrices = {d: boundary_matrix(2, 4, d) for d in range(1, 5)}
products = {d: (matrices[d - 1] @ matrices[d]).toarray() for d in range(2, 5)}
fig = plot_matrix(
    matrices[3].toarray().tolist(), title="boundary matrix: 2-cells (rows) of 3-cells (columns)"
)
(
    {d: m.shape for d, m in matrices.items()},
    {d: sorted(set(product.ravel().tolist())) for d, product in products.items()},
)

# %% [markdown]
# The homology of this complex is that of a point, $b_0 = 1$ and $b_d = 0$ for $d > 0$, as it must be for a ball. The
# computation is exact linear algebra over $\mathbb{F}_2$.

# %%
(
    boundary_squared_is_zero(2, 5),
    betti_numbers_mod2(2, 4),
    betti_numbers_mod2(2, 5),
    round(incidence_density(2, 5), 4),
)

# %% [markdown]
# Over $\mathbb{F}_2$ orientations are invisible. To work over $\mathbb{Z}$ each incidence needs a sign, and the signs
# must make each diamond anticommute. Canonical forms carry exactly this information.

# %% [markdown]
# ## 4. Residues and boundaries of polygons
#
# For a positive geometry the **residue** of the canonical form along a boundary component is the canonical form of
# that component [ArkaniHamedBaiLam2017]. So $\operatorname{Res}$ is a boundary operator on forms. For a polygon:
#
# - the residue along the edge $(i, i{+}1)$ is the form of an interval, $\dfrac{(b - a)\,dt}{(t - a)(b - t)}$ up to
#   orientation;
# - the residue of that at an endpoint is $\pm 1$, the form of a point.

# %%
Z = moment_curve_data([-2, -1, 0, 1, 2], 3)
fig = plot_residue_structure(Z)
edges = {i: polygon_edge_residue(Z, i) for i in range(1, 6)}
{i: (sp.factor(form.terms[(0,)]), ends) for i, (form, _coordinate, ends) in edges.items()}

# %% [markdown]
# Each vertex is reached from two edges, and the two leading residues are $+1$ and $-1$. Their sum vanishes at every
# vertex. That cancellation is $\partial^2 = 0$ with signs: taking the boundary twice, along two different edges into
# the same vertex, gives opposite orientations.

# %%
recursion = validate_polygon_form(Z)
at_vertex = {}
for (edge, vertex), value in recursion.value["leading_residues"].items():
    at_vertex.setdefault(vertex, []).append((edge, value))
at_vertex

# %% [markdown]
# ## 5. Orientation conventions
#
# A canonical form is defined up to the orientation of the geometry. The conventions of the library, checked below (the interval was checked in notebook 08):
#
# | Object | Convention | Consequence |
# | --- | --- | --- |
# | interval $[a, b]$ | residue $+1$ at $a$, $-1$ at $b$ | reversing the interval flips the form |
# | chart of $\mathbb{P}^m$ | $Y = (1, y_1, \dots, y_m)$, measure $dy_1 \wedge \dots \wedge dy_m$ | swapping two coordinates flips the form |
# | simplex | vertices in the order given | an odd permutation of the labels flips the function when $m$ is even |
# | polygon | vertices counter-clockwise | reversing the vertex order flips the function |
# | brackets | $\langle Y\,a_1 \dots a_m\rangle$ with the rows of $Y$ first | $Y \to g\,Y$ multiplies every bracket by $\det g$ |
# | cyclic closure | $(-1)^{k-1}\langle Y\,n\,1\rangle > 0$ for $m = 2$ | the twisted cyclic symmetry of notebook 04 |

# %%
Y = [[1, Fraction(1, 3), 2]]
simplex_signs = [simplex_function(Y, Z, labels) for labels in ((1, 2, 3), (2, 1, 3), (2, 3, 1))]
polygon_signs = (canonical_function(Y, Z), canonical_function(Y, Z[::-1]))
x, y, u, v = sp.symbols("x y u v")
swapped_chart = pullback(orthant_form([x, y]), [u, v], {x: v, y: u})
simplex_signs, polygon_signs, swapped_chart

# %%
params = AmplituhedronParams(n=6, k=2, m=2)
Z2 = standard_data(params)
Y2 = image_point(sample_positive(2, 6, "bridge", seed=1).matrix, Z2).value
g = [[0, 1], [1, 0]]  # det g = -1: exchange the rows of Y
Y2_swapped = [Y2[1], Y2[0]]
ratios = {
    bracket(Y2_swapped, Z2, labels) / bracket(Y2, Z2, labels) for labels in ((1, 2), (2, 3), (3, 5), (6, 1))
}
closure_signs = {}
for k in (1, 2, 3):
    data = standard_data(AmplituhedronParams(n=7, k=k, m=2))
    inside = image_point(sample_positive(k, 7, "bridge", seed=1).matrix, data).value
    closure_signs[k] = (-1) ** (k - 1) * bracket(inside, data, (7, 1)) > 0
ratios, closure_signs

# %% [markdown]
# Because every bracket changes by the same factor $\det g$, statements such as "all boundary brackets have one sign"
# are well defined on the Grassmannian, and statements such as "this bracket is positive" are not, unless a
# representative is fixed. The membership tests of the library use the first kind (notebook 05).

# %% [markdown]
# ## Validation

# %%
assert by_bruhat == by_matroid and len(by_bruhat) == 5 == int(matrices[3].sum(axis=0)[0, 0])
assert all(g.dimension() == cell.dimension() - 1 for g in by_bruhat)
assert is_in_closure(point, top) and len(coboundary_cells(point, all_cells)) == 4
assert polynomial.subs(q, -1) == 1 and diamond_property(P) and is_eulerian(P)
assert moebius == {0: {1}, 1: {-1}, 2: {1}, 3: {-1}}, "Moebius function (-1)^codimension below the top cell"
assert all(euler_characteristic(k, n) == 1 for (k, n) in ((1, 4), (2, 4), (2, 5)))
assert [matrices[d].shape for d in range(1, 5)] == [(6, 12), (12, 10), (10, 4), (4, 1)]
assert all(set(product.ravel().tolist()) <= {0, 2} for product in products.values()), (
    "diamonds: 0 or 2 cells between"
)
assert all(not (product % 2).any() for product in products.values())
assert boundary_squared_is_zero(2, 5)
assert betti_numbers_mod2(2, 4) == [1, 0, 0, 0, 0] and betti_numbers_mod2(2, 5) == [1, 0, 0, 0, 0, 0, 0]
assert all(np.asarray(matrices[1].sum(axis=0)).ravel() == 2), "every 1-cell has two endpoints"
assert recursion.value["valid"]
assert (
    all(sorted(value for _edge, value in pairs) == [-1, 1] for pairs in at_vertex.values())
    and len(at_vertex) == 5
)
assert simplex_signs[1] == -simplex_signs[0] and simplex_signs[2] == simplex_signs[0]
assert polygon_signs[1] == -polygon_signs[0] and polygon_signs[0] == Fraction(66, 35)
assert swapped_chart.terms == {(0, 1): -1 / (u * v)}
assert ratios == {-1} and all(closure_signs.values())
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Boundaries of positroid cells by the affine Bruhat order [KnutsonLamSpeyer2013], [Postnikov2006].
# - $\mathrm{Gr}_{\ge 0}(k, n)$ is a closed ball [GalashinKarpLam2022]; its face poset is Eulerian (Williams, 2007).
# - Residues of canonical forms are canonical forms of boundaries [ArkaniHamedBaiLam2017].
#
# **Exact computations**
#
# - The Bruhat rule and matroid containment give the same boundaries.
# - Integer products of consecutive boundary matrices of $\mathrm{Gr}_{\ge 0}(2, 4)$ have entries $0$ and $2$ only; the
#   mod-2 homology of $\mathrm{Gr}_{\ge 0}(2, 4)$ and $\mathrm{Gr}_{\ge 0}(2, 5)$ is that of a point.
# - At every vertex of the pentagon the two leading residues are $+1$ and $-1$.
# - Each orientation convention in the table, including the sign $(-1)^{k-1}$ of the cyclic closure for $k = 1, 2, 3$.
#
# **Numerical evidence**
#
# - None: everything above is exact.
#
# **Open questions**
#
# - The library works with mod-2 boundary matrices. A consistent choice of integer signs for all incidences of
#   positroid cells exists by regularity of the CW complex, but is not implemented here.
# - For amplituhedra with $n > k + m$ the boundary stratification itself is only experimental in this library
#   (notebook 06), so no chain complex is built for them.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            ["Postnikov2006", "KnutsonLamSpeyer2013", "GalashinKarpLam2022", "ArkaniHamedBaiLam2017"]
        )
    )
)

# %% [markdown]
# ---
# Previous: [12 · Research results and analysis](12_research_analysis.ipynb) ·
# Next: [14 · Triangulations and canonical form reconstruction](14_triangulation_form_reconstruction.ipynb)
