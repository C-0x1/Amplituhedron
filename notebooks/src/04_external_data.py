# %% [markdown]
# # 04 · Positive external data
#
# **Objectives**
#
# - Build external data $Z$ on the moment curve and validate it exactly.
# - Understand the symmetries of positive data: projective equivalence, reflection and the twisted cyclic shift.
# - Generate reproducible random positive data.
# - Measure how brackets respond to a perturbation of $Z$, and how positivity is lost in a collinear limit.
# - Keep the data symbolic and read positivity off factorised brackets.
#
# **Prerequisites.** Notebooks 01 to 03.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
from fractions import Fraction

import sympy as sp
from IPython.display import Markdown, display

from amplituhedron.core import AmplituhedronParams, PositivityError, Status, matmul
from amplituhedron.grassmannian import sample_positive
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import (
    boundary_brackets,
    bracket_symbolic,
    collinear_limit,
    condition_number_of_map,
    data_report,
    image_point,
    is_positive_data,
    membership_report,
    moment_curve_data,
    ordered_minors,
    projectively_equivalent,
    random_positive_data,
    sensitivity_report,
    standard_data,
    twisted_shift,
    validate_data,
)
from amplituhedron.viz import plot_moment_curve, plot_polygon, plot_sweep

# %% [markdown]
# ## 1. Moment-curve data and its validation
#
# The external data of $\mathcal{A}_{n,k,m}$ is an $n \times (k+m)$ matrix $Z$ whose **ordered maximal minors**
# $\langle a_1 \dots a_{k+m}\rangle$, $a_1 < \dots < a_{k+m}$, are all positive. In physics, row $a$ is the momentum
# twistor of particle $a$ [Hodges2013] extended by $k$ extra components. The standard example puts the rows on the moment curve,
# $Z_a = (1, t_a, \dots, t_a^{k+m-1})$ with $t_1 < \dots < t_n$, where every minor is a Vandermonde determinant.

# %%
params = AmplituhedronParams(n=6, k=2, m=2)
Z = standard_data(params)
report = data_report(Z)
display(
    Markdown(
        f"**Status: {report.status.value}.** {params.label}: rank {report.value['rank']}, {report.value['num_minors']} ordered minors, between {report.value['min_minor']} and {report.value['max_minor']}"
    )
)
Z

# %%
fig = plot_moment_curve([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

# %% [markdown]
# `validate_data` is the gate every computation passes through. It rejects a wrong shape and it rejects data that is not
# positive, saying which minor fails.

# %%
swapped = [Z[1], Z[0], *Z[2:]]
try:
    validate_data(swapped, params)
    message = "accepted"
except PositivityError as error:
    message = str(error)
message, data_report(swapped).value["min_minor"]

# %% [markdown]
# ## 2. Symmetries of positive data
#
# **Projective equivalence.** The amplituhedron depends on $Z$ only up to $Z \mapsto D\,Z\,G$ with $D$ a positive
# diagonal matrix (rescaling each particle) and $G \in GL^+_{k+m}$ (a change of basis). The library decides this
# equivalence exactly.

# %%
G = [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]
Z_G = matmul(Z, G)
(
    is_positive_data(Z_G),
    projectively_equivalent(Z, Z_G),
    projectively_equivalent(Z, random_positive_data(6, 4, seed=1)),
)

# %% [markdown]
# **Twisted cyclic shift.** Moving the first row to the end multiplies every minor that contains it by
# $(-1)^{k+m-1}$. The twisted shift
#
# $$(Z_1, Z_2, \dots, Z_n) \longmapsto (Z_2, \dots, Z_n, (-1)^{k-1} Z_1)$$
#
# repairs the sign exactly when $m$ is even. So positive data has a cyclic symmetry for $m = 2, 4$, and none for odd $m$.
#
# **Reflection.** Reversing the order of the rows multiplies every minor by $(-1)^{d(d-1)/2}$ with $d = k + m$, so it
# preserves positivity for $d = 4$ and destroys it for $d = 3$.

# %%
shifted = twisted_shift(Z, params.k)
plain_shift = [*Z[1:], Z[0]]
odd_m = moment_curve_data(range(1, 6), 2)  # k = 1, m = 1
{
    "twisted shift, m = 2": is_positive_data(shifted),
    "plain shift, m = 2": is_positive_data(plain_shift),
    "twisted shift, m = 1": is_positive_data(twisted_shift(odd_m, 1)),
    "reflection, d = 4": is_positive_data(Z[::-1]),
    "reflection, d = 3": is_positive_data(moment_curve_data(range(1, 6), 3)[::-1]),
}

# %% [markdown]
# The twisted shift on $Z$ pairs with the twisted shift on $C$: the image of the shifted pair is the same point $Y$, so
# the boundary brackets are permuted cyclically.

# %%
C = sample_positive(2, 6, "bridge", seed=1).matrix
C_shifted = [[*row[1:], -row[0]] for row in C]
Y = image_point(C, Z).value
Y_shifted = image_point(C_shifted, shifted).value
(
    Y_shifted == Y,
    sorted(map(str, boundary_brackets(Y, Z, 2).values()))
    == sorted(map(str, boundary_brackets(Y_shifted, shifted, 2).values())),
)

# %% [markdown]
# ## 3. Random positive data
#
# Moment-curve data is special: it lies on a low-dimensional family. `random_positive_data` draws data from the samplers
# of notebook 02, with a seed, so that conclusions can be tested away from the moment curve.

# %%
for method in ("moment", "cauchy", "bridge"):
    R = random_positive_data(6, 4, seed=5, method=method)
    summary = data_report(R).value
    display(
        Markdown(
            f"- **{method}**: positive = {summary['positive']}, minors between {float(summary['min_minor']):.3g} and {float(summary['max_minor']):.3g}"
        )
    )

# %%
R = random_positive_data(6, 4, seed=5, method="bridge")
R

# %% [markdown]
# ## 4. Sensitivity of brackets
#
# A bracket $\langle Y\,a\,b\rangle$ with $Y = C Z$ is a polynomial in the entries of $Z$, so its response to a
# perturbation $Z \to Z + \varepsilon D$ can be computed exactly. The report compares the first-order prediction from the
# exact gradient with exact recomputation. The difference must be of second order in $\varepsilon$.

# %%
sensitivity = sensitivity_report(C, Z, 2, Fraction(1, 1000), seed=0)
first = sensitivity.value["brackets"][(1, 2)]
display(
    Markdown(
        f"**Status: {sensitivity.status.value}.** inside before: {sensitivity.value['inside_before']}, after: {sensitivity.value['inside_after']}"
    )
)
{name: float(value) for name, value in first.items()}

# %%
epsilons = [Fraction(1, 10**j) for j in range(3, 9)]
errors = [sensitivity_report(C, Z, 2, eps, seed=0).value["max_abs_error"] for eps in epsilons]
rows = [
    {"eps": float(eps), "max error of the first-order prediction": float(err)}
    for eps, err in zip(epsilons, errors, strict=True)
]
fig = plot_sweep(rows, x="eps", y="max error of the first-order prediction")
fig.axes[0].set_xscale("log")
fig.axes[0].set_yscale("log")
[float(err / eps**2) for eps, err in zip(epsilons, errors, strict=True)]

# %% [markdown]
# The ratio error$/\varepsilon^2$ settles to a constant: the gradient is right and the remainder is quadratic. The
# condition number of the map, by contrast, is a floating-point quantity and is labelled `numeric`.

# %%
condition_number_of_map(C, Z)

# %% [markdown]
# **A collinear limit.** Slide $Z_3$ towards $Z_2$: $Z_3(t) = Z_2 + t\,(Z_3 - Z_2)$. The data stays positive for every
# $t > 0$, the smallest minor tends to zero linearly, and at $t = 0$ positivity is lost.

# %%
ts = [Fraction(1), Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000), Fraction(0)]
limit = [
    (
        str(t),
        is_positive_data(collinear_limit(Z, 2, t)),
        str(data_report(collinear_limit(Z, 2, t)).value["min_minor"]),
    )
    for t in ts
]
limit

# %% [markdown]
# ## 5. Symbolic data
#
# With symbolic parameters the same functions return factorised expressions. For the polygon ($k = 1$, $m = 2$) with
# vertices on the parabola and a point $Y = (1, x, y)$:

# %%
t1, t2, t3, x, y = sp.symbols("t1 t2 t3 x y", real=True)
Z_symbolic = sp.Matrix([[1, t, t**2] for t in (t1, t2, t3)])
minor_123 = sp.factor(Z_symbolic.det())
edge_12 = sp.factor(bracket_symbolic(sp.Matrix([[1, x, y]]), Z_symbolic, (1, 2)))
display(Markdown(f"$\\langle 1\\,2\\,3\\rangle = {sp.latex(minor_123)}$"))
display(Markdown(f"$\\langle Y\\,1\\,2\\rangle = {sp.latex(edge_12)}$"))

# %% [markdown]
# The minor is positive for $t_1 < t_2 < t_3$, for all values at once. The bracket factors as $(t_2 - t_1)$ times the
# affine function $y - (t_1 + t_2)\,x + t_1 t_2$, which vanishes on the chord through vertices $1$ and $2$ and is positive
# above it: the bracket is the equation of the edge.

# %%
polygon = moment_curve_data([-2, -1, 0, 1, 2], 3)
inside_point = [[1, 0, 2]]
fig = plot_polygon(polygon, Y=inside_point)
membership_report(inside_point, polygon, 2).value["inside"]

# %% [markdown]
# ## Validation

# %%
assert report.value["positive"] and report.status is Status.EXACT
assert (
    report.value["num_minors"] == 15 and report.value["min_minor"] == 12 and report.value["max_minor"] == 240
)
assert all(value > 0 for value in ordered_minors(Z).values())
assert message.startswith("6 ordered maximal minor(s) are not positive")
assert projectively_equivalent(Z, Z_G) and not projectively_equivalent(Z, random_positive_data(6, 4, seed=1))
assert is_positive_data(shifted) and not is_positive_data(plain_shift)
assert not is_positive_data(twisted_shift(odd_m, 1)), "no cyclic symmetry for odd m"
assert is_positive_data(Z[::-1]) and not is_positive_data(moment_curve_data(range(1, 6), 3)[::-1])
assert Y_shifted == Y
assert all(
    is_positive_data(random_positive_data(6, 4, seed=5, method=method))
    for method in ("moment", "cauchy", "bridge")
)
assert random_positive_data(6, 4, seed=5, method="bridge") == R
assert sensitivity.status is Status.EXACT and sensitivity.value["inside_after"]
assert first["exact"] - first["predicted"] == first["error"]
ratios = [err / eps**2 for eps, err in zip(epsilons, errors, strict=True)]
assert all(abs(a / b - 1) < Fraction(1, 10) for a, b in zip(ratios[2:], ratios[3:], strict=False)), (
    "second-order remainder"
)
assert [positive for _, positive, _ in limit] == [True, True, True, True, False]
assert sp.expand(minor_123 - (t2 - t1) * (t3 - t1) * (t3 - t2)) == 0
assert sp.expand(edge_12 - (t2 - t1) * (y - (t1 + t2) * x + t1 * t2)) == 0
assert membership_report(inside_point, polygon, 2).value["inside"]
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Vandermonde determinants: moment-curve data is positive for increasing parameters.
# - The twisted cyclic symmetry of the amplituhedron for even $m$ [ArkaniHamedTrnka2014].
#
# **Exact computations**
#
# - Every positivity decision, the projective-equivalence tests, and the first-order and exact brackets of the
#   sensitivity report.
# - The remainder of the first-order prediction divided by $\varepsilon^2$ is constant to within $10\%$ over the last
#   four decades, as a second-order remainder must be.
# - In the collinear limit the data is positive for every $t > 0$ tested and not positive at $t = 0$.
#
# **Numerical evidence**
#
# - The condition number of the map $C \mapsto C Z$ for this sample is about $67$ (`numeric`).
#
# **Open questions**
#
# - How the geometry of $\mathcal{A}_{n,k,m}(Z)$ depends on $Z$ beyond its combinatorial type is not settled in general;
#   later notebooks compare invariants across data and label the outcomes `experimental`.

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["ArkaniHamedTrnka2014", "Hodges2013"])))

# %% [markdown]
# ---
# Previous: [03 · Positivity and minor verification](03_positivity_verification.ipynb) ·
# Next: [05 · The amplituhedron map](05_amplituhedron_mapping.ipynb)
