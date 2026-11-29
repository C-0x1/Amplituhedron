# %% [markdown]
# # 08 · Canonical forms
#
# **Objectives**
#
# - Work with differential forms and residues symbolically, and state the recursive definition of a canonical form.
# - Compute canonical functions of simplices and polygons exactly.
# - See triangulation independence, and the spurious poles that cancel to make it possible.
# - Identify the numerator of a polygon form with the adjoint polynomial.
# - Evaluate the canonical function of the $m = 2$ amplituhedron for $k = 2$ in two independent ways.
#
# **Prerequisites.** Notebooks 01 to 07.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
from fractions import Fraction

import sympy as sp
from IPython.display import Markdown, display

from amplituhedron.core import AmplituhedronParams, DegeneracyError, Status
from amplituhedron.forms import (
    adjoint_degree,
    adjoint_polynomial,
    adjoint_value,
    canonical_function,
    canonical_function_full,
    canonical_function_symbolic,
    d,
    denominator_value,
    dlog,
    edge_intersections,
    independence_check,
    interval_form,
    iterated_residue,
    m2_cell_function,
    no_spurious_poles,
    omega_m2,
    omega_m2_jacobian,
    orthant_form,
    polygon_fan,
    residue,
    simplex_function,
    spurious_poles,
    validate_polygon_form,
    vanishes_on_residual_points,
    wedge_all,
    weight_check,
)
from amplituhedron.grassmannian import sample_positive, to_chart
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import (
    image_point,
    in_kermit_cell,
    kermit_cells,
    moment_curve_data,
    standard_data,
    z_bracket,
)
from amplituhedron.viz import (
    plot_adjoint_curve,
    plot_canonical_function,
    plot_residue_structure,
    plot_spurious_poles,
)

# %% [markdown]
# ## 1. Exterior algebra and residues
#
# A **positive geometry** is a region $X$ with a unique top-degree rational form $\Omega(X)$, its **canonical form**,
# defined by recursion [ArkaniHamedBaiLam2017]:
#
# - $\Omega$ has only simple poles, all on the boundary of $X$;
# - the residue of $\Omega$ along each boundary component is the canonical form of that component;
# - for a point, $\Omega = \pm 1$.
#
# The interval $[a, b]$ is the first example: $\Omega = \dfrac{(b - a)\,dx}{(x - a)(b - x)} = d\log\dfrac{x - a}{b - x}$,
# with residue $+1$ at $a$ and $-1$ at $b$.

# %%
x, y = sp.symbols("x y")
interval = interval_form(x, 1, 3)
interval, residue(interval, x, 1), residue(interval, x, 3)

# %% [markdown]
# For the positive quadrant, $\Omega = \dfrac{dx \wedge dy}{x\,y}$. Taking residues one after the other lands on the
# vertex with value $\pm 1$, and the sign records the orientation: forms anticommute.

# %%
quadrant = orthant_form([x, y])
first = iterated_residue(quadrant, [(x, 0), (y, 0)])
second = iterated_residue(quadrant, [(y, 0), (x, 0)])
quadrant, residue(quadrant, x, 0), first, second

# %% [markdown]
# Canonical forms are wedge products of $d\log$'s in good coordinates, so they are closed.

# %%
wedge = wedge_all([dlog([x, y], x), dlog([x, y], x + y)])
wedge, d(interval_form(x, 1, 3))

# %% [markdown]
# ## 2. Simplices and polygons
#
# In projective language a point is $Y = (1, y_1, \dots, y_m)$ and the form is
# $\Omega = \underline{\Omega}(Y)\,d^m y$ with $\underline{\Omega}$ the **canonical function**. For the triangle with
# vertices $Z_a, Z_b, Z_c$,
#
# $$\underline{\Omega}(Y) = \frac{\langle a\,b\,c\rangle^2}{\langle Y\,a\,b\rangle\,\langle Y\,b\,c\rangle\,\langle Y\,c\,a\rangle} .$$
#
# A convex polygon is triangulated by a fan, and its canonical function is the sum over the triangles. The first
# number below is the function of the triangle $(3, 4, 5)$ alone; it is negative because $Y$ lies outside that triangle.
# The second is the function of the pentagon.

# %%
Z = moment_curve_data([-2, -1, 0, 1, 2], 3)
Y = [[1, Fraction(1, 3), 2]]
triangle = simplex_function(Y, Z, (3, 4, 5))
triangle, canonical_function(Y, Z)

# %%
fig = plot_canonical_function(Z, resolution=120)

# %% [markdown]
# The function is positive inside and blows up at every edge. The recursive definition can be checked symbolically:
# the residue along each edge is the interval form of that edge, and every leading residue at a vertex is $\pm 1$.

# %%
recursion = validate_polygon_form(Z)
fig = plot_residue_structure(Z)
display(Markdown(f"**Status: {recursion.status.value}.** valid = {recursion.value['valid']}"))
recursion.value["leading_residues"]

# %% [markdown]
# ## 3. Triangulation independence
#
# The canonical form is unique, so every triangulation must give the same function. The contributions of the triangles
# differ, and some are negative at a point outside the triangle, but the sums agree exactly.

# %%
{ref: [str(simplex_function(Y, Z, simplex)) for simplex in polygon_fan(5, ref)] for ref in (1, 3)}

# %%
independence = independence_check(Y, Z)
display(
    Markdown(f"**Status: {independence.status.value}.** independent = {independence.value['independent']}")
)
{ref: str(value) for ref, value in independence.value["values"].items()}

# %% [markdown]
# ## 4. Spurious poles
#
# Each triangle of the fan from vertex $1$ has poles on the chords $(1, 3)$ and $(1, 4)$, which are not edges of the
# polygon. In the sum these **spurious poles** cancel. The cancellation is visible in two ways.
#
# First, numerically delicate but exactly true: at a point *on* a chord the individual terms are undefined, and the
# library refuses to evaluate them, while a fan from another vertex gives the finite value.

# %%
on_chord = [[1, 0, 2]]  # on the line through vertices 1 and 4
fig = plot_spurious_poles(Z, ref=1)
try:
    canonical_function(on_chord, Z, polygon_fan(5, 1))
    outcome = "evaluated"
except DegeneracyError as error:
    outcome = str(error)
spurious_poles(Z, 1), outcome, canonical_function(on_chord, Z, polygon_fan(5, 3))

# %% [markdown]
# Second, symbolically: the reduced rational function has exactly the five edge brackets in its denominator.

# %%
function = sp.factor(canonical_function_symbolic(Z))
display(Markdown(f"$\\underline{{\\Omega}} = {sp.latex(function)}$"))
no_spurious_poles(Z)

# %% [markdown]
# ## 5. The adjoint polynomial
#
# Over the common denominator $\prod_i \langle Y\,i\,i{+}1\rangle$ the numerator of a convex $n$-gon is a polynomial of
# degree $n - 3$: the **adjoint** [Warren1996]. It is characterised, up to scale, by vanishing at the *residual points*,
# the $\binom{n}{2} - n$ intersections of the lines of non-adjacent edges. Vanishing there cancels the
# unwanted double poles where two edge lines meet outside the polygon; for amplituhedra see [RanestadSinnTelen2024].

# %%
adjoint = adjoint_polynomial(Z)
fig = plot_adjoint_curve(Z)
adjoint.as_expr(), adjoint_degree(Z), len(edge_intersections(Z)), vanishes_on_residual_points(Z)

# %%
ratio = adjoint_value(Y[0], Z) / denominator_value(Y[0], Z)
ratio, canonical_function(Y, Z)

# %% [markdown]
# ## 6. The $m = 2$ amplituhedron for $k = 2$
#
# For $k \ge 2$ the amplituhedron is not a polytope, but it is still a positive geometry for $m = 2$, and the kermit
# triangulation of notebook 07 gives its canonical function as a sum over cells
# [ArkaniHamedThomasTrnka2018], [ParisiShermanBennettWilliams2023]. Each cell contributes
# $\prod_r d\log x_r\,d\log y_r$ in its positive coordinates.

# %%
params = AmplituhedronParams(n=6, k=2, m=2)
Z2 = standard_data(params)
Y2 = image_point(sample_positive(2, 6, "wide", seed=3).matrix, Z2).value
omega = omega_m2(Y2, Z2)
display(
    Markdown(
        f"**Status: {omega.status.value}.** {omega.provenance.method}; $\\underline{{\\Omega}}(Y) \\approx {float(omega.value):.6e}$ (the exact value is a rational number)"
    )
)
{
    cell: (in_kermit_cell(Y2, Z2, cell), f"{float(m2_cell_function(Y2, Z2, cell)):.3e}")
    for cell in kermit_cells(6, 2)
}

# %% [markdown]
# **An independent evaluation.** The closed formula for a cell can be checked against the Jacobian of the map
# $y \mapsto (\log x_r, \log y_r)$ computed symbolically, at the representative $Y = [\mathrm{Id} \mid y]$. The two
# agree up to the orientation sign.

# %%
Y_chart = to_chart(Y2, (1, 2))
agreement = {
    cell: abs(m2_cell_function(Y_chart, Z2, cell)) == abs(omega_m2_jacobian(Y_chart, Z2, cell))
    for cell in kermit_cells(6, 2)
}
agreement

# %% [markdown]
# **Weight.** The canonical function is not a function on the Grassmannian but a density: under $Y \to G\,Y$ it scales
# as $\det(G)^{-(k+m)}$, here $\det(G)^{-4}$.
#
# **The case $n = k + m$.** When $Z$ is square the amplituhedron is the positive Grassmannian and the function is one
# over the product of the consecutive brackets. The kermit sum, which has a single cell for $n = 4$, reproduces it.

# %%
G = [[2, 1], [1, 3]]
Z4 = moment_curve_data(range(1, 5), 4)
Y4 = image_point(sample_positive(2, 4, "bridge", seed=1).matrix, Z4).value
weight_check(Y2, Z2, G), omega_m2(Y4, Z4).value, canonical_function_full(Y4, Z4, 2)

# %% [markdown]
# ## Validation

# %%
assert residue(interval, x, 1).terms == {(): 1} and residue(interval, x, 3).terms == {(): -1}
assert first.terms == {(): 1} and second.terms == {(): -1}, "forms anticommute"
assert not d(interval).terms
a, b, c = 3, 4, 5
assert triangle == z_bracket(Z, (a, b, c)) ** 2 / (
    z_bracket([*Y, *Z], (1, a + 1, b + 1))
    * z_bracket([*Y, *Z], (1, b + 1, c + 1))
    * z_bracket([*Y, *Z], (1, c + 1, a + 1))
)
assert canonical_function(Y, Z) == Fraction(66, 35)
assert recursion.status is Status.EXACT and recursion.value["valid"]
assert set(recursion.value["leading_residues"].values()) == {1, -1}
assert independence.value["independent"] and set(independence.value["values"].values()) == {Fraction(66, 35)}
assert spurious_poles(Z, 1) == [(1, 3), (1, 4)] and outcome.startswith("Y lies on")
assert canonical_function(on_chord, Z, polygon_fan(5, 3)) == adjoint_value(
    on_chord[0], Z
) / denominator_value(on_chord[0], Z)
assert no_spurious_poles(Z) and len(sp.fraction(function)[1].as_ordered_factors()) == 5
assert adjoint_degree(Z) == 2 and len(edge_intersections(Z)) == 5 and vanishes_on_residual_points(Z)
assert ratio == canonical_function(Y, Z)
assert omega.status is Status.THEOREM and omega.value > 0
assert omega.value == sum(m2_cell_function(Y2, Z2, cell) for cell in kermit_cells(6, 2))
assert sum(in_kermit_cell(Y2, Z2, cell) for cell in kermit_cells(6, 2)) == 1
assert all(agreement.values()), "closed formula and Jacobian agree up to sign"
assert weight_check(Y2, Z2, G)
assert omega_m2(Y4, Z4).value == canonical_function_full(Y4, Z4, 2) > 0
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Existence and uniqueness of canonical forms of positive geometries, and triangulation independence
#   [ArkaniHamedBaiLam2017].
# - The adjoint as the numerator of the canonical form of a polytope [Warren1996].
# - The kermit triangulation of the $m = 2$ amplituhedron [ParisiShermanBennettWilliams2023].
#
# **Exact computations**
#
# - The canonical function of the pentagon at $Y = (1, \tfrac13, 2)$ is $\tfrac{66}{35}$ from the fan at every vertex,
#   and equals the adjoint divided by the product of the edge brackets.
# - Residues along all five edges and all ten leading residues, symbolically.
# - The $m = 2$ function for $k = 2$, $n = 6$ as an exact sum of six cell functions, positive at an interior point, with
#   each cell function confirmed by an independent Jacobian computation.
#
# **Numerical evidence**
#
# - Only the heat map of the canonical function is floating point.
#
# **Open questions**
#
# - Positivity of the canonical function inside the amplituhedron is observed here at single points only. For
#   $m = 4$, positivity of the amplitude inside the amplituhedron is a conjecture with strong evidence
#   [ArkaniHamedHodgesTrnka2015].
# - A general description of the adjoint of the amplituhedron beyond polytopes is an active subject
#   [RanestadSinnTelen2024].

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "ArkaniHamedBaiLam2017",
                "Warren1996",
                "RanestadSinnTelen2024",
                "ArkaniHamedThomasTrnka2018",
                "ParisiShermanBennettWilliams2023",
                "ArkaniHamedHodgesTrnka2015",
            ]
        )
    )
)

# %% [markdown]
# ---
# Previous: [07 · Triangulations and cell decompositions](07_triangulation_cells.ipynb) ·
# Next: [09 · Scattering amplitudes](09_scattering_amplitudes.ipynb)
