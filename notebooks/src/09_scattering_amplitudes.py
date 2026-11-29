# %% [markdown]
# # 09 · Scattering amplitudes
#
# **Objectives**
#
# - Set up massless kinematics with spinors and with momentum twistors, exactly.
# - Compare the Parke–Taylor formula with an independent computation by Berends–Giele recursion.
# - Write the NMHV tree as a sum of R-invariants and recognise it as the canonical function of the $k = 1$, $m = 4$
#   amplituhedron.
# - Verify the linear relations among colour-ordered amplitudes: cyclicity, reflection, U(1) decoupling, Kleiss–Kuijf
#   and BCJ.
#
# **Prerequisites.** Notebooks 01, 05 and 08. Some familiarity with gauge-theory amplitudes helps; [Dixon1996] and
# [ElvangHuang2015] are standard introductions.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
from fractions import Fraction

from IPython.display import Markdown, display

from amplituhedron.core import Status
from amplituhedron.forms import omega_k1
from amplituhedron.grassmannian import sample_positive
from amplituhedron.physics import (
    Kinematics,
    angle,
    bcj_fundamental,
    count_independent,
    cyclic_invariance,
    cyclicity,
    gauge_check,
    kinematics_from_twistors,
    kleiss_kuijf,
    mhv_amplitude,
    mhv_symbolic,
    nmhv_split_six,
    nmhv_tree,
    nmhv_tree_bcfw,
    num_bcfw_terms,
    planar_invariant,
    positive_twistors,
    r_invariant,
    random_kinematics,
    reflection,
    schouten_check,
    six_term_identity,
    square,
    standard_amplitude,
    to_latex,
    twistors_from_kinematics,
    u1_decoupling,
    validate_kinematics,
    x_squared,
)
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import image_point, membership_report, moment_curve_data
from amplituhedron.viz import plot_benchmark_comparison, plot_twistor_configuration

# %% [markdown]
# ## 1. Spinors
#
# A massless momentum in four dimensions is a rank-one $2 \times 2$ matrix, $p_i = \lambda_i \tilde\lambda_i$. In split
# signature the spinors are real and independent, so they can be taken rational and every amplitude below is an exact
# rational number. The invariants are
#
# $$\langle i\,j\rangle = \det(\lambda_i, \lambda_j), \qquad [i\,j] = \det(\tilde\lambda_i, \tilde\lambda_j), \qquad
# s_{ij} = (p_i + p_j)^2 = \langle i\,j\rangle [i\,j] .$$
#
# `random_kinematics` solves momentum conservation $\sum_i \lambda_i \tilde\lambda_i = 0$ exactly.

# %%
kin = random_kinematics(6, seed=3)
check = validate_kinematics(kin)
display(
    Markdown(
        f"**Status: {check.status.value}.** valid = {check.value['valid']}, violations: {check.value['violations']}"
    )
)
angle(kin.lam, 1, 2), square(kin.lamt, 1, 2), planar_invariant(kin, 1, 3)

# %% [markdown]
# Two-component spinors satisfy the Schouten identity
# $\langle i\,j\rangle\langle k\,l\rangle + \langle i\,k\rangle\langle l\,j\rangle + \langle i\,l\rangle\langle j\,k\rangle = 0$,
# the three-term Plücker relation of $\mathrm{Gr}(2, n)$ from notebook 01: the $\lambda$'s are a point of $\mathrm{Gr}(2, n)$.

# %%
schouten_check(kin.lam, 1, 2, 3, 4)

# %% [markdown]
# ## 2. Momentum twistors
#
# For colour-ordered amplitudes, define dual points by $p_i = x_{i+1} - x_i$. A **momentum twistor**
# $Z_i = (\lambda_i, \mu_i)$ with $\mu_i = x_i \lambda_i$ encodes them, and *any* $n$ twistors define momentum-conserving
# massless kinematics [Hodges2013]. Planar invariants become four-brackets:
#
# $$x_{ij}^2 = \frac{\langle i{-}1\ i\ j{-}1\ j\rangle}{\langle i{-}1\ i\rangle\langle j{-}1\ j\rangle} .$$
#
# These $Z_i$ are the rows of the external data of the $m = 4$ amplituhedron, before the $k$ extra components are
# appended.

# %%
twistors = twistors_from_kinematics(kin)
recovered = kinematics_from_twistors(twistors)
(
    recovered.lamt == kin.lamt,
    x_squared(twistors, 1, 3) == planar_invariant(kin, 1, 3),
    x_squared(twistors, 1, 4) == planar_invariant(kin, 1, 4),
)

# %%
fig = plot_twistor_configuration(positive_twistors(7))

# %% [markdown]
# ## 3. Parke–Taylor against Berends–Giele
#
# The colour-ordered tree amplitude with two negative-helicity gluons $i, j$ is given by the Parke–Taylor formula
# [ParkeTaylor1986],
#
# $$A_n(i^-, j^-) = \frac{\langle i\,j\rangle^4}{\langle 1\,2\rangle\langle 2\,3\rangle \cdots \langle n\,1\rangle} .$$
#
# The library also computes amplitudes with no formula at all: the Berends–Giele recursion [BerendsGiele1988] builds
# off-shell currents from the Feynman rules, with explicit polarisation vectors. The two computations share no code
# beyond the spinor brackets.

# %%
display(
    Markdown(
        f"$A_5(1^-, 2^-) = {to_latex(mhv_symbolic(5, 1, 2))}$, with $a_{{pq}} = \\langle p\\,q\\rangle$ for $p < q$"
    )
)
comparison = {}
for n in (4, 5, 6, 7):
    k_n = random_kinematics(n, seed=1)
    helicities = [-1, -1] + [1] * (n - 2)
    comparison[n] = (standard_amplitude(k_n, helicities), mhv_amplitude(k_n, 1, 2))
fig = plot_benchmark_comparison({f"n = {n}": abs(float(pair[0])) for n, pair in comparison.items()})
{n: (str(pair[0]), pair[0] == pair[1]) for n, pair in comparison.items()}

# %% [markdown]
# Polarisation vectors depend on arbitrary reference spinors, and a physical amplitude does not. Changing them is an
# exact test of gauge invariance, and it is also a test of the recursion, because individual currents do change.

# %%
other_reference = ((Fraction(1), Fraction(4)), (Fraction(-2), Fraction(3)))
(
    gauge_check(kin, [-1, -1, 1, 1, 1, 1], other_reference),
    gauge_check(kin, [-1, 1, -1, 1, -1, 1], other_reference),
)

# %% [markdown]
# ## 4. NMHV amplitudes and R-invariants
#
# With three negative helicities there is no one-term formula. For six gluons in the split configuration
# $(1^-, 2^-, 3^-, 4^+, 5^+, 6^+)$ a closed form with two terms is known [ManganoParkeXu1988]. Berends–Giele reproduces
# it exactly.

# %%
split = [-1, -1, -1, 1, 1, 1]
standard_amplitude(kin, split) == nmhv_split_six(kin), float(nmhv_split_six(kin))

# %% [markdown]
# In $\mathcal{N} = 4$ super-Yang–Mills the NMHV tree, divided by the MHV tree, is a sum of **R-invariants**
# [DrummondHenn2009], [MasonSkinner2009]. In the bosonised variables of the amplituhedron, with $Y$ a point of
# $\mathbb{P}^4$ and $Z_a \in \mathbb{R}^5$,
#
# $$[a\,b\,c\,d\,e] = \frac{\langle a\,b\,c\,d\,e\rangle^4}{\langle Y\,a\,b\,c\,d\rangle\langle Y\,b\,c\,d\,e\rangle\langle Y\,c\,d\,e\,a\rangle\langle Y\,d\,e\,a\,b\rangle\langle Y\,e\,a\,b\,c\rangle},$$
#
# which is exactly the canonical function of the simplex with vertices $Z_a, \dots, Z_e$ (notebook 08). The BCFW
# recursion [BrittoCachazoFengWitten2005] gives
#
# $$\frac{A_n^{\text{NMHV}}}{A_n^{\text{MHV}}} = \sum_{2 \le i < j - 1 \le n - 2} [1\ i\ i{+}1\ j\ j{+}1],$$
#
# a triangulation of the cyclic polytope $C(n, 4)$. So the NMHV tree **is** the canonical function of the $k = 1$,
# $m = 4$ amplituhedron [ArkaniHamedTrnka2014].

# %%
Z = moment_curve_data(range(1, 8), 5)
Y = image_point(sample_positive(1, 7, "bridge", seed=2).matrix, Z).value
inside = membership_report(Y, Z, 4)
values = {
    "sum of R-invariants": nmhv_tree(Y, Z),
    "BCFW recursion": nmhv_tree_bcfw(Y, Z),
    "canonical function of C(7, 4)": omega_k1(Y, Z).value,
}
display(
    Markdown(
        f"$Y$ inside: {inside.value['inside']} (`{inside.status.value}`); {num_bcfw_terms(7, 1)} terms for $n = 7$"
    )
)
{name: float(value) for name, value in values.items()}, len(set(values.values()))

# %% [markdown]
# R-invariants satisfy a **six-term identity**: for any six labels, the alternating sum of the six invariants obtained
# by dropping one label vanishes. Geometrically, it says that two triangulations of a cyclic polytope with six vertices
# give the same canonical function. Together with cyclic invariance, which is not manifest in the BCFW sum, it is the
# simplest instance of triangulation independence in physics.

# %%
(
    six_term_identity(Y, Z, (1, 2, 3, 4, 5, 6)),
    six_term_identity(Y, Z, (1, 2, 4, 5, 6, 7)),
    cyclic_invariance(Y, Z),
)

# %% [markdown]
# The number of BCFW terms of the N$^k$MHV tree is a Narayana number,
# $\frac{1}{n-3}\binom{n-3}{k}\binom{n-3}{k+1}$: the number of cells in a triangulation of $\mathcal{A}_{n,k,4}$.

# %%
{(n, k): num_bcfw_terms(n, k) for n in (6, 7, 8) for k in (1, 2)}

# %% [markdown]
# ## 5. Relations among colour-ordered amplitudes
#
# Of the $n!$ orderings only a few are independent:
#
# - **cyclicity** and **reflection**, $A(n, \dots, 1) = (-1)^n A(1, \dots, n)$;
# - **U(1) decoupling**: the sum over all insertions of one gluon among the others vanishes;
# - **Kleiss–Kuijf** [KleissKuijf1989], leaving $(n-2)!$;
# - **BCJ** [BernCarrascoJohansson2008], leaving $(n-3)!$.
#
# The library verifies them exactly on Parke–Taylor factors, that is, on MHV amplitudes with the common numerator
# removed.

# %%
relations = {
    "cyclicity": cyclicity(kin),
    "reflection": reflection(kin),
    "U(1) decoupling": u1_decoupling(kin),
    "Kleiss-Kuijf, alpha = (2, 3), beta = (4, 5)": kleiss_kuijf(kin, [2, 3], [4, 5]),
    "fundamental BCJ": bcj_fundamental(kin),
}
table = ["| relation | holds | status |", "| --- | --- | --- |"]
table += [f"| {name} | {result.value} | `{result.status.value}` |" for name, result in relations.items()]
display(Markdown("\n".join(table)))
count_independent(6)

# %% [markdown]
# The relations hold for every helicity configuration, not only MHV. As an independent check, here is U(1) decoupling
# for the NMHV configuration, computed with Berends–Giele: gluon $1$ is inserted in each of the five positions among
# $2, \dots, 6$, and the five amplitudes are added.


# %%
def reordered(kin, order):
    """The same particles in another colour order."""
    return Kinematics([kin.lam[i - 1] for i in order], [kin.lamt[i - 1] for i in order])


insertions = [(*range(2, 2 + p), 1, *range(2 + p, 7)) for p in range(1, 6)]
terms = [standard_amplitude(reordered(kin, order), [split[i - 1] for i in order]) for order in insertions]
[float(term) for term in terms], sum(terms)

# %% [markdown]
# ## Validation

# %%
assert check.status is Status.EXACT and check.value["valid"]
assert angle(kin.lam, 1, 2) * square(kin.lamt, 1, 2) == planar_invariant(kin, 1, 3), "s_12 = <12>[12]"
assert schouten_check(kin.lam, 1, 2, 3, 4)
assert recovered.lamt == kin.lamt and x_squared(twistors, 1, 4) == planar_invariant(kin, 1, 4)
assert all(pair[0] == pair[1] for pair in comparison.values()), (
    "Parke-Taylor equals Berends-Giele for n = 4..7"
)
assert gauge_check(kin, [-1, 1, -1, 1, -1, 1], other_reference)
assert standard_amplitude(kin, split) == nmhv_split_six(kin)
assert inside.value["inside"]
assert len(set(values.values())) == 1 and values["BCFW recursion"] > 0
assert nmhv_tree(Y, Z) == sum(
    r_invariant(Y, Z, 1, i, i + 1, j, j + 1) for i in range(2, 6) for j in range(i + 2, 7)
)
assert six_term_identity(Y, Z, (1, 2, 3, 4, 5, 6)) == 0 and cyclic_invariance(Y, Z)
assert [num_bcfw_terms(n, 1) for n in (6, 7, 8)] == [3, 6, 10] and [
    num_bcfw_terms(n, 2) for n in (6, 7, 8)
] == [1, 6, 20]
assert all(result.value and result.status is Status.EXACT for result in relations.values())
assert count_independent(6) == {"cyclic": 120, "kk": 24, "bcj": 6}
assert sum(terms) == 0 and all(term != 0 for term in terms), "U(1) decoupling for an NMHV amplitude"
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - The Parke–Taylor formula [ParkeTaylor1986], proved by Berends and Giele [BerendsGiele1988].
# - BCFW recursion [BrittoCachazoFengWitten2005] and the R-invariant form of NMHV trees [DrummondHenn2009].
# - The NMHV tree as the canonical function of the cyclic polytope $C(n, 4)$ [ArkaniHamedTrnka2014].
# - Kleiss–Kuijf and BCJ relations [KleissKuijf1989], [BernCarrascoJohansson2008].
#
# **Exact computations**
#
# - Parke–Taylor and Berends–Giele agree as rational numbers for $n = 4, \dots, 7$; the six-gluon split NMHV amplitude
#   agrees with its closed form; both are independent of the reference spinors.
# - Three evaluations of the seven-point NMHV tree agree: the R-invariant sum, the BCFW recursion and the fan
#   triangulation of $C(7, 4)$.
# - U(1) decoupling holds for a six-gluon NMHV amplitude computed from Feynman rules.
#
# **Numerical evidence**
#
# - None is needed: every number in this notebook is rational. Only the bar chart converts to floats.
#
# **Open questions**
#
# - For $k \ge 2$ the tree amplitude is conjecturally the canonical function of $\mathcal{A}_{n,k,4}$. The BCFW cells
#   are proved to triangulate it [EvenZoharLakrecTessler2021]; the library's own $m = 4$, $k \ge 2$ results keep the
#   label `conjectural` where they depend on the sign-flip description.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "ParkeTaylor1986",
                "BerendsGiele1988",
                "ManganoParkeXu1988",
                "KleissKuijf1989",
                "BernCarrascoJohansson2008",
                "BrittoCachazoFengWitten2005",
                "DrummondHenn2009",
                "MasonSkinner2009",
                "Hodges2013",
                "ArkaniHamedTrnka2014",
                "EvenZoharLakrecTessler2021",
                "Dixon1996",
                "ElvangHuang2015",
            ]
        )
    )
)

# %% [markdown]
# ---
# Previous: [08 · Canonical forms](08_canonical_forms.ipynb) ·
# Next: [10 · Numerical validation and experiments](10_numerical_validation.ipynb)
