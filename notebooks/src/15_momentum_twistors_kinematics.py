# %% [markdown]
# # 15 · Momentum twistors and scattering kinematics
#
# **Objectives**
#
# - Convert between spinors and momentum twistors in both directions, exactly.
# - Express planar invariants and square brackets through four-brackets.
# - Build cross-ratios and test dual conformal invariance.
# - Use the validators, and see what they report on broken data.
# - Connect positive external data to a region of kinematic space.
#
# **Prerequisites.** Notebook 09 for spinors, notebook 04 for positive data.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. Everything computed here is `exact`.

# %%
# %matplotlib inline
from fractions import Fraction

from IPython.display import Markdown, display

from amplituhedron.core import Status
from amplituhedron.physics import (
    Kinematics,
    add,
    angle,
    cross_ratio,
    four_bracket,
    hexagon_cross_ratios,
    is_dual_conformal_invariant,
    kinematics_from_twistors,
    momentum,
    planar_invariant,
    positive_twistors,
    random_kinematics,
    random_twistors,
    square,
    square_from_brackets,
    twistors_from_kinematics,
    validate_kinematics,
    x_squared,
)
from amplituhedron.research import bibliography_markdown, explain_topic
from amplituhedron.tree import is_positive_data, moment_curve_data
from amplituhedron.viz import plot_sweep, plot_twistor_configuration

# %% [markdown]
# ## 1. From spinors to twistors and back
#
# Momentum conservation, $\sum_i \lambda_i \tilde\lambda_i = 0$, is a quadratic constraint on spinors. Momentum
# twistors solve it once and for all [Hodges2013]. Define **dual coordinates** by $p_i = x_{i+1} - x_i$, a closed
# polygon with light-like edges, and set
#
# $$Z_i = (\lambda_i,\ \mu_i), \qquad \mu_i = x_i\,\lambda_i .$$
#
# The point $x_i$ is recovered as the line through $Z_{i-1}$ and $Z_i$. The library fixes the origin by $x_1 = 0$.

# %%
display(explain_topic("momentum twistor"))

# %%
kin = random_kinematics(6, seed=3)
Z = twistors_from_kinematics(kin)
total_momentum = add(*[momentum(kin.lam, kin.lamt, i) for i in range(1, 7)])
[[str(entry) for entry in row] for row in Z[:3]], total_momentum

# %% [markdown]
# In the other direction no constraint has to be solved. *Any* six twistors with non-vanishing
# $\langle i\,i{+}1\rangle$ define massless, momentum-conserving kinematics, through Hodges' formula
#
# $$\tilde\lambda_i = \frac{\langle i{-}1\,i\rangle\,\mu_{i+1} + \langle i{+}1\,i{-}1\rangle\,\mu_i + \langle i\,i{+}1\rangle\,\mu_{i-1}}{\langle i{-}1\,i\rangle\langle i\,i{+}1\rangle} .$$

# %%
recovered = kinematics_from_twistors(Z)
free = kinematics_from_twistors(random_twistors(7, seed=4))
free_check = validate_kinematics(free)
recovered.lam == kin.lam, recovered.lamt == kin.lamt, free_check.value

# %% [markdown]
# ## 2. Four-brackets and dual coordinates
#
# The natural invariants of twistors are the determinants $\langle i\,j\,k\,l\rangle = \det(Z_i, Z_j, Z_k, Z_l)$. Planar
# invariants, the squared distances between dual points, are ratios of them:
#
# $$x_{ij}^2 = (p_i + \dots + p_{j-1})^2 = \frac{\langle i{-}1\ i\ j{-}1\ j\rangle}{\langle i{-}1\ i\rangle\,\langle j{-}1\ j\rangle},
# \qquad [i\ i{+}1] = \frac{\langle i{-}1\ i\ i{+}1\ i{+}2\rangle}{\langle i{-}1\ i\rangle\langle i\ i{+}1\rangle\langle i{+}1\ i{+}2\rangle} .$$
#
# Both are verified against the spinors for every admissible pair.

# %%
pairs = [(i, j) for i in range(1, 7) for j in range(i + 2, 7) if (i, j) != (1, 6)]
distances = {(i, j): (x_squared(Z, i, j), planar_invariant(kin, i, j)) for i, j in pairs}
squares = {i: (square_from_brackets(Z, i), square(kin.lamt, i, i % 6 + 1)) for i in range(1, 7)}
str(four_bracket(Z, 1, 2, 3, 4)), {pair: str(values[0]) for pair, values in list(distances.items())[:4]}

# %% [markdown]
# The dictionary to the amplituhedron: the poles of a planar tree amplitude are at $x_{ij}^2 = 0$, that is, at
# $\langle i{-}1\ i\ j{-}1\ j\rangle = 0$. These have the same form as the boundary brackets
# $\langle Y\,i\,i{+}1\,j\,j{+}1\rangle$ of the $m = 4$ amplituhedron, with $Y$ projected out: physical poles are
# facets [ArkaniHamedTrnka2014].

# %% [markdown]
# ## 3. Cross-ratios and dual conformal invariance
#
# Planar $\mathcal{N} = 4$ amplitudes have a hidden **dual conformal symmetry**: conformal transformations of the
# points $x_i$ [DrummondHennKorchemskySokatchev2010]. On twistors it acts linearly, $Z \mapsto Z\,G$ with
# $G \in SL(4)$, together with the rescaling $Z_i \to t_i Z_i$ of each particle. Four-brackets are $SL(4)$ invariant.
# A single $x_{ij}^2$ is not dual conformally invariant, because the two-brackets in its denominator are not. The
# **cross-ratios**
#
# $$u_{ij,kl} = \frac{x_{ij}^2\,x_{kl}^2}{x_{ik}^2\,x_{jl}^2}$$
#
# are. For six particles there are three independent ones.

# %%
twistors = random_twistors(6, seed=1)
invariant = is_dual_conformal_invariant(lambda T: cross_ratio(T, 1, 3, 4, 6), twistors, seed=2)
not_invariant = is_dual_conformal_invariant(lambda T: x_squared(T, 1, 3), twistors, seed=2)
bracket_ratio = is_dual_conformal_invariant(
    lambda T: (
        four_bracket(T, 1, 2, 3, 4)
        * four_bracket(T, 4, 5, 6, 1)
        / (four_bracket(T, 1, 2, 4, 5) * four_bracket(T, 3, 4, 6, 1))
    ),
    twistors,
    seed=2,
)
invariant, not_invariant, bracket_ratio, [str(u) for u in hexagon_cross_ratios(twistors)]

# %% [markdown]
# The third test shows the rule of thumb: a ratio of four-brackets in which every label appears equally often upstairs
# and downstairs is invariant, with no need for two-brackets at all.

# %% [markdown]
# ## 4. Validators
#
# `validate_kinematics` checks momentum conservation and genericity, and lists every violated condition instead of
# stopping at the first.

# %%
shifted = Kinematics(kin.lam, [[entry + 1 for entry in row] for row in kin.lamt])
collinear = Kinematics([kin.lam[0], kin.lam[0], *kin.lam[2:]], kin.lamt)
good_report = validate_kinematics(kin)
{
    "original": good_report.value["violations"],
    "shifted lambda-tilde": validate_kinematics(shifted).value["violations"],
    "two equal spinors": validate_kinematics(collinear).value["violations"],
}

# %% [markdown]
# ## 5. Positive kinematics
#
# Take the twistors on the moment curve, $Z_i = (1, i, i^2, i^3)$. All ordered four-brackets are positive: this is
# positive external data for $m = 4$ in the sense of notebook 04, with $k = 0$. For such data every planar invariant is
# positive,
#
# $$x_{ij}^2 > 0 \quad \text{for all non-adjacent } i, j,$$
#
# so positive data picks out a region of kinematic space in which no physical pole is crossed.

# %%
P = positive_twistors(7)
fig = plot_twistor_configuration(P)
invariants = {(i, j): x_squared(P, i, j) for i in range(1, 8) for j in range(i + 2, 8) if (i, j) != (1, 7)}
is_positive_data(P), all(value > 0 for value in invariants.values()), str(min(invariants.values()))

# %% [markdown]
# Random twistors are not positive, and their invariants have both signs.

# %%
R = random_twistors(7, seed=4)
random_invariants = [x_squared(R, i, j) for (i, j) in invariants]
is_positive_data(R), sum(value < 0 for value in random_invariants), len(random_invariants)

# %% [markdown]
# Inside the positive region the hexagon cross-ratios stay between $0$ and $1$. Move the last twistor along the moment
# curve, $t_6 = 5 + s$, and follow them exactly.

# %%
family = []
for s in (Fraction(1, 4), Fraction(1, 2), 1, 2, 4, 8, 16, 32):
    us = hexagon_cross_ratios(moment_curve_data([1, 2, 3, 4, 5, 5 + s], 4))
    family.append({"s": float(s), **{f"u{index + 1}": float(u) for index, u in enumerate(us)}, "exact": us})
rows = [{"s": row["s"], "u": row[name], "cross-ratio": name} for row in family for name in ("u1", "u2", "u3")]
fig = plot_sweep(rows, x="s", y="u", series="cross-ratio")
fig.axes[0].set_xscale("log")
[(row["s"], [str(u) for u in row["exact"]]) for row in family[:3]]

# %% [markdown]
# ## Validation

# %%
assert total_momentum == [[0, 0], [0, 0]]
assert recovered.lam == kin.lam and recovered.lamt == kin.lamt, (
    "spinors -> twistors -> spinors is the identity"
)
assert free_check.status is Status.EXACT and free_check.value["valid"]
assert all(a == b for a, b in distances.values()) and len(distances) == 9
assert all(a == b for a, b in squares.values())
assert planar_invariant(kin, 1, 3) == angle(kin.lam, 1, 2) * square(kin.lamt, 1, 2)
assert invariant and bracket_ratio and not not_invariant
assert good_report.value["violations"] == []
assert "momentum is not conserved" in validate_kinematics(shifted).value["violations"]
assert not validate_kinematics(collinear).value["valid"]
assert is_positive_data(P) and all(value > 0 for value in invariants.values())
assert not is_positive_data(R) and any(value < 0 for value in random_invariants)
assert hexagon_cross_ratios(positive_twistors(6)) == (Fraction(1, 9), Fraction(1, 9), Fraction(5, 9))
assert all(0 < u < 1 for row in family for u in row["exact"]), "cross-ratios stay in (0, 1) on positive data"
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Momentum twistors parameterise momentum-conserving massless kinematics [Hodges2013], [MasonSkinner2009].
# - Dual conformal symmetry of planar $\mathcal{N} = 4$ amplitudes [DrummondHennKorchemskySokatchev2010].
#
# **Exact computations**
#
# - The round trip spinors → twistors → spinors is the identity on the sample.
# - Nine planar invariants and six square brackets agree with their four-bracket formulas.
# - A cross-ratio is invariant under a random $SL(4)$ map and rescalings; a single $x_{ij}^2$ is not.
# - On the moment curve with seven points all fourteen planar invariants are positive, and along the family tested the
#   three hexagon cross-ratios lie strictly between $0$ and $1$.
#
# **Numerical evidence**
#
# - None: only the plots use floats.
#
# **Open questions**
#
# - That positive data implies $x_{ij}^2 > 0$ follows from the bracket formula for the moment curve and for any
#   positive $Z$ with positive two-brackets. The observation that the hexagon cross-ratios lie in $(0, 1)$ is verified
#   here on one family only and is `experimental` beyond it.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            ["Hodges2013", "MasonSkinner2009", "DrummondHennKorchemskySokatchev2010", "ArkaniHamedTrnka2014"]
        )
    )
)

# %% [markdown]
# ---
# Previous: [14 · Triangulations and canonical form reconstruction](14_triangulation_form_reconstruction.ipynb) ·
# Next: [16 · Symbolic integration and differential equations](16_symbolic_integration_differential_equations.ipynb)
