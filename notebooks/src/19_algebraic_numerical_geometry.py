# %% [markdown]
# # 19 · Algebraic and numerical methods
#
# **Objectives**
#
# - Write the Grassmannian as a variety: the Plücker ideal, with explicit generators.
# - Use Gröbner bases for ideal membership and for elimination.
# - Compute the dimension of each positroid variety from its equations and compare with the combinatorial dimension.
# - Compare exact and floating-point roots, and repair approximate solutions by Newton's method.
#
# **Prerequisites.** Notebooks 01, 03 and 07.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
import mpmath
import sympy as sp
from IPython.display import Markdown, display

from amplituhedron.algebraic import (
    dimension_agrees,
    eliminate,
    exact_vs_numeric_roots,
    groebner_basis,
    ideal_contains_point,
    ideal_membership,
    jacobian_rank_at,
    local_dimension,
    newton_refine,
    plucker_polynomials,
    plucker_symbols,
    positroid_equations,
    three_term_polynomials,
    twisted_cubic_implicit,
    variety_dimension_at,
)
from amplituhedron.core import Status
from amplituhedron.grassmannian import grassmannian_dimension, maximal_minors, sample_positive
from amplituhedron.positroids import enumerate_cells
from amplituhedron.research import bibliography_markdown
from amplituhedron.viz import plot_f_vector, plot_sweep

# %% [markdown]
# ## 1. The Plücker ideal
#
# The Plücker embedding sends $\mathrm{Gr}(k, n)$ into $\mathbb{P}^{\binom{n}{k} - 1}$. Its image is cut out by the
# quadratic **Plücker relations**, which generate a prime ideal. For $\mathrm{Gr}(2, 4)$ there is a single relation, the
# Klein quadric; for $\mathrm{Gr}(2, 5)$ there are five, one for each choice of four indices.

# %%
relations_24 = plucker_polynomials(2, 4)
relations_25 = plucker_polynomials(2, 5)
display(Markdown(f"$\\mathrm{{Gr}}(2,4)$: ${sp.latex(relations_24[0])} = 0$"))
{
    (2, 4): len(relations_24),
    (2, 5): len(relations_25),
    (3, 6): (len(plucker_polynomials(3, 6)), len(three_term_polynomials(3, 6))),
}

# %% [markdown]
# For $k \ge 3$ the three-term relations are a proper subset of all the quadratic relations: $30$ of $45$ for
# $\mathrm{Gr}(3, 6)$ in the library's list. Any actual matrix satisfies all of them.

# %%
C = sample_positive(2, 5, "bridge", seed=1).matrix
corrupted = dict(maximal_minors(C))
corrupted[(1, 2)] += 1
ideal_contains_point(relations_25, maximal_minors(C)), ideal_contains_point(relations_25, corrupted)

# %% [markdown]
# ## 2. Gröbner bases and elimination
#
# A **Gröbner basis** is a generating set of an ideal for which division with remainder decides membership. For the
# Plücker ideal of $\mathrm{Gr}(2, 5)$ the five relations already form one in the graded reverse lexicographic order,
# reflecting the classical straightening law.

# %%
symbols = plucker_symbols(2, 5)
generators = list(symbols.values())
basis = groebner_basis(relations_25, generators)
display(
    Markdown(
        f"**Status: {basis.status.value}.** {basis.provenance.details['size']} elements, order {basis.provenance.details['order']}"
    )
)
multiple = sp.expand(relations_25[0] * symbols[(1, 2)] + relations_25[1] * symbols[(3, 5)])
(
    ideal_membership(multiple, relations_25, generators),
    ideal_membership(symbols[(1, 2)], relations_25, generators),
)

# %% [markdown]
# The second test says that $p_{12}$ does not vanish identically on the Grassmannian, as it should not.
#
# **Elimination** computes the equations of an image. The moment curve of earlier notebooks, $t \mapsto (t, t^2, t^3)$,
# is the twisted cubic. Eliminating $t$ from its parameterisation gives its implicit equations.

# %%
x, y, z, t = sp.symbols("x y z t")
implicit = eliminate([x - t, y - t**2, z - t**3], [t], [x, y, z])
on_curve = [equation.subs({x: 3, y: 9, z: 27}) for equation in implicit]
implicit, on_curve, implicit == twisted_cubic_implicit()

# %% [markdown]
# The twisted cubic needs three quadrics although it has codimension two: it is not a complete intersection. The
# amplituhedron is the image of a positive variety under a linear map, so finding its algebraic boundary is an
# elimination problem of the same kind, which is why it is hard in general.

# %% [markdown]
# ## 3. Dimensions of positroid varieties
#
# The Zariski closure of a positroid cell [Postnikov2006] is a **positroid variety**, defined by the Plücker relations together with
# the vanishing of the Plücker coordinates of all non-bases [KnutsonLamSpeyer2013]. Its dimension can be computed
# without combinatorics: at a point of the cell, the dimension of the variety is the number of variables minus the
# rank of the Jacobian of the equations, taken projectively. The library evaluates that rank exactly at a seeded random
# point of the cell and compares with the combinatorial dimension of notebook 07.

# %%
cells = enumerate_cells(2, 4)
example = cells[5]
equations = positroid_equations(example)
example.values, example.dimension(), variety_dimension_at(example), equations

# %%
agreement = {cell.values: (cell.dimension(), variety_dimension_at(cell)) for cell in cells}
by_dimension = {}
for combinatorial, algebraic in agreement.values():
    by_dimension.setdefault(combinatorial, set()).add(algebraic)
fig = plot_f_vector([sum(1 for pair in agreement.values() if pair[0] == d) for d in range(5)])
len(agreement), by_dimension, all(dimension_agrees(cell) for cell in enumerate_cells(2, 5)[:40])

# %% [markdown]
# All $33$ cells of $\mathrm{Gr}_{\ge 0}(2, 4)$ agree, and so do the forty largest cells of $\mathrm{Gr}_{\ge 0}(2, 5)$. The
# Jacobian rank at one random point equals the generic rank with probability one, and at a smooth point of a reduced
# scheme it gives the dimension, so this is a strong check rather than a proof for each cell.
#
# The same tool computes a local dimension for any system. The Klein quadric has dimension $4$ in $\mathbb{P}^5$:

# %%
klein_point = [
    maximal_minors(sample_positive(2, 4, "bridge", seed=2).matrix)[subset] for subset in plucker_symbols(2, 4)
]
klein_symbols = list(plucker_symbols(2, 4).values())
rank = jacobian_rank_at(relations_24, klein_symbols, klein_point)
rank, local_dimension(relations_24, klein_symbols, klein_point) - 1, grassmannian_dimension(2, 4)

# %% [markdown]
# ## 4. Exact versus numerical roots
#
# Polynomial systems are usually solved numerically. For a single polynomial the library computes the roots both ways
# and reports the largest difference. A harmless cubic first, then **Wilkinson's polynomial**
# $\prod_{i=1}^{20}(x - i)$, whose roots are the integers $1, \dots, 20$ and whose expanded coefficients are so large
# that `float64` cannot even represent them faithfully.

# %%
cubic = exact_vs_numeric_roots(sp.Poly(x**3 - 2 * x - 5, x))
wilkinson = exact_vs_numeric_roots(sp.Poly(sp.expand(sp.prod([x - i for i in range(1, 21)])), x))
rows = [
    {"root": index + 1, "log10 error": float(mpmath.log10(abs(value - (index + 1)) + mpmath.mpf(10) ** -17))}
    for index, value in enumerate(sorted(wilkinson.value["numeric"], key=lambda root: root.real))
]
fig = plot_sweep(rows, x="root", y="log10 error")
display(Markdown(f"**Status: {wilkinson.status.value}.**"))
cubic.value["max_difference"], wilkinson.value["max_difference"]

# %% [markdown]
# The cubic is recovered to rounding error. The Wilkinson roots near $14$ are wrong in the second decimal place: the
# problem is ill-conditioned in the monomial basis, however good the algorithm. This is the algebraic face of the
# conditioning discussion of notebook 10.
#
# **Newton refinement.** An approximate solution of a system can be polished in multi-precision arithmetic. Here a
# float approximation to a point of the circle $x^2 + y^2 = 1$ on the line $x = y$ is refined to forty digits.

# %%
refined = newton_refine([x**2 + y**2 - 1, x - y], [x, y], [0.7, 0.7], steps=8, digits=40)
with mpmath.workdps(45):
    refinement_error = abs(refined[0] - 1 / mpmath.sqrt(2))
mpmath.nstr(refined[0], 30), mpmath.nstr(refinement_error, 3)

# %% [markdown]
# A refined root is still `numeric`. It becomes a certified statement only with an interval test or an exact
# verification, as in notebook 10.

# %% [markdown]
# ## Validation

# %%
assert len(relations_24) == 1 and len(relations_25) == 5
assert len(plucker_polynomials(3, 6)) == 45 and len(three_term_polynomials(3, 6)) == 30
assert ideal_contains_point(relations_25, maximal_minors(C)) and not ideal_contains_point(
    relations_25, corrupted
)
assert basis.status is Status.EXACT and basis.provenance.details["size"] == 5
assert ideal_membership(multiple, relations_25, generators)
assert not ideal_membership(symbols[(1, 2)], relations_25, generators)
assert implicit == twisted_cubic_implicit() and all(value == 0 for value in on_curve) and len(implicit) == 4
assert sp.expand(implicit[0] - (x**2 - y)) == 0
assert (
    all(combinatorial == algebraic for combinatorial, algebraic in agreement.values())
    and len(agreement) == 33
)
assert (
    rank == 1
    and local_dimension(relations_24, klein_symbols, klein_point) - 1 == grassmannian_dimension(2, 4) == 4
)
assert cubic.value["max_difference"] < 1e-12
assert 1e-3 < wilkinson.value["max_difference"] < 1, "Wilkinson's polynomial is ill-conditioned"
assert refinement_error < mpmath.mpf(10) ** -35
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - The Plücker relations generate the ideal of the Grassmannian (classical).
# - Positroid varieties are cut out by the Plücker relations and the vanishing of non-bases [KnutsonLamSpeyer2013].
#
# **Exact computations**
#
# - Membership tests in the Plücker ideal of $\mathrm{Gr}(2, 5)$, and a Gröbner basis with five elements.
# - Implicit equations of the twisted cubic by elimination.
# - The dimension from equations equals the combinatorial dimension for all $33$ cells of $\mathrm{Gr}_{\ge 0}(2, 4)$ and
#   for the $40$ cells of $\mathrm{Gr}_{\ge 0}(2, 5)$ tested. Each is an exact rank at one seeded random point.
#
# **Numerical evidence**
#
# - Floating-point roots of Wilkinson's polynomial differ from the exact integers by more than $10^{-3}$ (`numeric`).
# - Newton refinement reaches $35$ correct digits in eight steps (`numeric`).
#
# **Open questions**
#
# - The algebraic boundary of the amplituhedron for general $n, k$ and $m = 4$ is not known in closed form.
#   Elimination, as for the twisted cubic, is the direct approach and does not scale; adjoint-based methods are studied
#   in [RanestadSinnTelen2024].

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["KnutsonLamSpeyer2013", "Postnikov2006", "RanestadSinnTelen2024"])))

# %% [markdown]
# ---
# Previous: [18 · Singularities, factorisation and Landau analysis](18_singularities_factorization_landau.ipynb) ·
# Next: [20 · High-performance computational geometry](20_high_performance_computational_geometry.ipynb)
