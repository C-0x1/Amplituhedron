# %% [markdown]
# # 18 · Singularities, factorisation and Landau analysis
#
# **Objectives**
#
# - Check the universal soft and collinear behaviour of tree amplitudes.
# - Measure multi-particle factorisation on a pole, and be clear that this measurement is experimental.
# - Derive the singularities of one-loop bubble, triangle and box integrals from the Landau equations.
# - Solve the Schubert problem of four lines, the geometry behind the leading singularity of the box.
#
# **Prerequisites.** Notebooks 09, 15 and 16.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. This notebook uses four of them, and the differences matter.

# %%
# %matplotlib inline

import sympy as sp
from IPython.display import Markdown, display

from amplituhedron.core import Status
from amplituhedron.integrals import (
    alpha_solution,
    bubble_thresholds,
    cayley_matrix,
    count_real_solutions,
    four_mass_discriminant,
    incidence,
    is_physical,
    landau_report,
    leading_landau_polynomial,
    leading_singularity_one_loop,
    lines_meeting_four,
    triangle_anomalous_threshold,
)
from amplituhedron.physics import (
    collinear_limit_check,
    cross_ratio,
    factorization_residue,
    pole_family,
    positive_twistors,
    random_kinematics,
    soft_factor,
    soft_limit_check,
)
from amplituhedron.research import bibliography_markdown
from amplituhedron.viz import plot_soft_limit, plot_sweep

# %% [markdown]
# ## 1. Soft limits
#
# Amplitudes are singular only where an intermediate particle can go on shell, and the residue there is a product of
# lower-point amplitudes. For canonical forms this is the statement that residues are forms of boundaries
# (notebooks 08 and 13). The simplest instance is the **soft limit**: when the momentum of a positive-helicity gluon
# $s$ between $a$ and $b$ goes to zero,
#
# $$A_n \;\longrightarrow\; \frac{\langle a\,b\rangle}{\langle a\,s\rangle\langle s\,b\rangle}\; A_{n-1} .$$
#
# For MHV amplitudes this is not only a limit: the Parke–Taylor formula factorises exactly, so the ratio is $1$ at
# every scale. The check is run with exact rational kinematics.

# %%
soft = soft_limit_check(6, seed=1)
kin = random_kinematics(6, seed=1)
display(Markdown(f"**Status: {soft.status.value}.** {soft.provenance.method}"))
(
    [str(scale) for scale in soft.value["scales"]],
    [str(ratio) for ratio in soft.value["ratios"]],
    str(soft_factor(kin, 3)),
)

# %% [markdown]
# ## 2. Collinear limits
#
# When two adjacent gluons become collinear, $p_a \to z P$ and $p_{a+1} \to (1 - z) P$, the amplitude develops a pole
# $1/\langle a\ a{+}1\rangle$ whose coefficient is a universal **splitting amplitude** times $A_{n-1}$. Here the limit is
# approached numerically: the ratio to the prediction is not $1$ at finite separation, and its deviation should fall
# linearly with the separation $\epsilon$.

# %%
collinear = collinear_limit_check(6, seed=1)
fig = plot_soft_limit([abs(1 - ratio) for ratio in collinear.value["ratios"]], collinear.value["scales"])
display(Markdown(f"**Status: {collinear.status.value}.**"))
list(zip(collinear.value["scales"], collinear.value["errors"], strict=True))

# %% [markdown]
# ## 3. Factorisation on a multi-particle pole (experimental)
#
# On a pole $s_{123} \to 0$ a six-point amplitude should factorise as
#
# $$s_{123}\,A_6 \;\longrightarrow\; \sum_{h = \pm} A_4(1, 2, 3, -P^{h})\; A_4(P^{-h}, 4, 5, 6) .$$
#
# The library builds a momentum-conserving family that approaches the pole and evaluates both sides with the
# Berends–Giele recursion. The sub-amplitudes need an on-shell intermediate momentum, which the family only reaches in
# the limit, so they are evaluated slightly off shell with reference spinors. With the conventions used, the ratio of
# the two sides should tend to $-1$. All of this makes the result `experimental`.

# %%
family = pole_family(6, (1, 2, 3), seed=1)
residue = factorization_residue(family, (1, 2, 3), [-1, -1, 1, -1, 1, 1])
rows = [
    {"t": float(t), "|ratio + 1|": error}
    for t, error in zip(residue.value["ts"], residue.value["errors"], strict=True)
]
fig = plot_sweep(rows, x="t", y="|ratio + 1|")
fig.axes[0].set_xscale("log")
fig.axes[0].set_yscale("log")
display(Markdown(f"**Status: {residue.status.value}.** expected limit {residue.value['expected_limit']}"))
[
    (str(t), round(float(ratio), 4))
    for t, ratio in zip(residue.value["ts"], residue.value["ratios"], strict=True)
]

# %% [markdown]
# The deviation from $-1$ shrinks with $t$, by a factor approaching ten per decade, as a simple pole requires. Three
# points are consistent with factorisation and do not establish it.

# %% [markdown]
# ## 4. Landau equations at one loop
#
# Where can a Feynman integral be singular? The **Landau equations** [Landau1959] give necessary conditions: every
# propagator is either on shell or has vanishing Feynman parameter, and the loop momentum is pinched. For a one-loop
# polygon with internal masses $m_i$ and dual points $q_i$ the leading singularity is at the zeros of the determinant
# of the **Cayley matrix**
#
# $$Y_{ij} = \tfrac12\bigl(m_i^2 + m_j^2 - (q_i - q_j)^2\bigr) .$$
#
# The Feynman parameters at the singular point are a null vector of $Y$. The singularity lies on the physical sheet
# only if they can all be chosen non-negative.

# %%
bubble = landau_report("bubble")
display(Markdown(f"**Status: {bubble.status.value}.** bubble: ${sp.latex(bubble.value['polynomial'])}$"))
bubble.value["cayley_matrix"], bubble.value["singular"], bubble_thresholds(1, 2)

# %% [markdown]
# The bubble is singular at the **normal threshold** $s = (m_1 + m_2)^2$ and at the **pseudo-threshold**
# $s = (m_1 - m_2)^2$. The null vectors tell them apart: only the first has positive Feynman parameters.

# %%
normal = alpha_solution(cayley_matrix([1, 4], {(1, 2): 9}))
pseudo = alpha_solution(cayley_matrix([1, 4], {(1, 2): 1}))
(normal, is_physical(normal)), (pseudo, is_physical(pseudo))

# %% [markdown]
# The triangle with internal mass $m$ and two external masses $M$ has, besides $s = 0$, the **anomalous threshold**
#
# $$s = 4 M^2 - \frac{M^4}{m^2},$$
#
# which is not at the mass of any intermediate state.

# %%
triangle = landau_report("triangle")
sp.factor(triangle.value["polynomial"]), triangle_anomalous_threshold()

# %% [markdown]
# For the massless box the Cayley determinant is $(s t / 4)^2$: the leading singularities are at $s = 0$ and $t = 0$
# only. In the variable $x = t/s$ of notebook 16 these are $x = 0$ and $x = \infty$; the third letter, $1 + x$,
# corresponds to $u = -s - t = 0$ and comes from a different kind of singularity.

# %%
box = landau_report("box")
box.value["cayley_matrix"], box.value["polynomial"], leading_landau_polynomial(box.value["cayley_matrix"])

# %% [markdown]
# ## 5. The Schubert problem of four lines
#
# In momentum-twistor space a loop momentum is a line $(A B)$ in $\mathbb{P}^3$, and a propagator
# $\langle A\,B\ i{-}1\ i\rangle$ vanishes when that line meets the line $(i{-}1, i)$. Cutting the four propagators of a
# box asks for the lines that meet four given lines. Schubert's classical answer is **two**
# [ArkaniHamedEtAl2011], [Hodges2013]. They are the roots of a quadratic equation, so over the reals there are two or
# none.

# %%
Z = positive_twistors(8)
lines = [[Z[0], Z[1]], [Z[2], Z[3]], [Z[4], Z[5]], [Z[6], Z[7]]]
schubert = lines_meeting_four(*lines)
incidences = [
    [sp.simplify(incidence(solution, line)) for line in lines] for solution in schubert["solutions"]
]
(
    schubert["discriminant"],
    count_real_solutions(*lines),
    incidences,
    [str(entry) for entry in schubert["solutions"][0][0]],
)

# %% [markdown]
# For these positive twistors the two solutions are real and involve $\sqrt{21}$: they are not rational even though
# the data is. The discriminant plays the role of $\lambda^2$ in the four-mass box function of notebook 16. In terms of
# the two cross-ratios $u, v$ of the four dual points, its sign is the sign of
#
# $$\Delta = (1 - u - v)^2 - 4 u v ,$$
#
# as the two configurations below confirm.

# %%
u = cross_ratio(Z, 2, 4, 6, 8)
v = cross_ratio(Z, 4, 6, 8, 2)
same = leading_singularity_one_loop(Z, 2, 4, 6, 8)
(
    str(u),
    str(v),
    str(four_mass_discriminant(u, v)),
    same["real"],
    same["discriminant"] == schubert["discriminant"],
)

# %% [markdown]
# Four lines with no real transversal exist as well. For the integer configuration below the discriminant is negative
# and the two solutions are complex conjugates.

# %%
points = [
    [1, -2, 1, 0],
    [3, -3, -2, -3],
    [0, -2, -3, 2],
    [-2, 0, 2, 1],
    [2, 0, 1, 3],
    [-2, 2, 3, 2],
    [1, 0, -2, 1],
    [2, -3, 0, 2],
]
complex_lines = [
    [points[0], points[1]],
    [points[2], points[3]],
    [points[4], points[5]],
    [points[6], points[7]],
]
complex_case = lines_meeting_four(*complex_lines)
u_c, v_c = cross_ratio(points, 2, 4, 6, 8), cross_ratio(points, 4, 6, 8, 2)
complex_case["discriminant"], count_real_solutions(*complex_lines), str(four_mass_discriminant(u_c, v_c))

# %% [markdown]
# ## Validation

# %%
assert all(ratio == 1 for ratio in soft.value["ratios"]) and soft.value["converges"]
assert collinear.status is Status.NUMERIC
errors = collinear.value["errors"]
assert errors[0] > errors[1] > errors[2] and 5 < errors[0] / errors[1] < 20 and 5 < errors[1] / errors[2] < 20
assert residue.status is Status.EXPERIMENTAL and residue.value["expected_limit"] == -1
factor_errors = residue.value["errors"]
assert factor_errors[0] > factor_errors[1] > factor_errors[2] and factor_errors[2] < 0.1
assert bubble.status is Status.EXACT and bubble_thresholds(1, 2) == {1, 9}
assert is_physical(normal) and not is_physical(pseudo)
m, M, s = sp.symbols("m M s")
anomalous = next(value for value in triangle_anomalous_threshold() if value != 0)
assert {str(symbol) for symbol in anomalous.free_symbols} == {"m", "M"}
assert (
    sp.simplify(
        anomalous.subs({symbol: {"m": m, "M": M}[str(symbol)] for symbol in anomalous.free_symbols})
        - (4 * M**2 - M**4 / m**2)
    )
    == 0
)
box_symbols = {str(symbol): symbol for symbol in box.value["polynomial"].free_symbols}
assert sp.simplify(box.value["polynomial"] - (box_symbols["s"] * box_symbols["t"] / 4) ** 2) == 0
assert count_real_solutions(*lines) == 2 and schubert["discriminant"] > 0
assert all(entry == 0 for row in incidences for entry in row), "both solutions meet all four lines"
assert four_mass_discriminant(u, v) > 0 and same["real"]
assert count_real_solutions(*complex_lines) == 0 and complex_case["discriminant"] < 0
assert four_mass_discriminant(u_c, v_c) < 0, "the sign of the discriminant is the sign of (1 - u - v)^2 - 4uv"
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Soft and collinear factorisation of tree amplitudes; for MHV amplitudes the soft factorisation is an identity of
#   the Parke–Taylor formula [ParkeTaylor1986], [Dixon1996].
# - The Landau equations [Landau1959].
# - Two lines meet four general lines in $\mathbb{P}^3$ (Schubert).
#
# **Exact computations**
#
# - The soft ratio is exactly $1$ at three scales.
# - Landau polynomials of the bubble, triangle and massless box, symbolically, with the thresholds they imply.
# - Both solutions of the Schubert problem, with square roots, and their incidence with all four lines.
# - On two configurations, the sign of the Schubert discriminant equals the sign of $(1 - u - v)^2 - 4uv$.
#
# **Numerical evidence**
#
# - The deviation from the collinear prediction falls linearly with the separation (`numeric`, three scales).
#
# **Experimental results**
#
# - The measured factorisation ratio approaches $-1$ on the pole $s_{123} \to 0$, with a deviation below $0.1$ at
#   $t = 10^{-4}$ (`experimental`: off-shell sub-amplitudes, three points, one helicity configuration).
#
# **Open questions**
#
# - The Landau equations give necessary conditions. Which solutions are actual singularities on the physical sheet
#   needs more analysis than the positivity test of the Feynman parameters shown here.
# - How Landau singularities of loop amplitudes follow from the boundary structure of the loop amplituhedron is
#   studied in [DennenSpradlinVolovich2016].

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "ParkeTaylor1986",
                "Dixon1996",
                "Landau1959",
                "ArkaniHamedEtAl2011",
                "Hodges2013",
                "DennenSpradlinVolovich2016",
            ]
        )
    )
)

# %% [markdown]
# ---
# Previous: [17 · Cluster algebras and amplituhedron connections](17_cluster_algebras.ipynb) ·
# Next: [19 · Algebraic and numerical methods](19_algebraic_numerical_geometry.ipynb)
