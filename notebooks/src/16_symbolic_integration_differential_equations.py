# %% [markdown]
# # 16 · Symbolic integration and differential equations
#
# **Objectives**
#
# - Check functional equations of polylogarithms to many digits, and understand them through symbols.
# - Compute symbols, test integrability, and prove the five-term relation at the level of the symbol.
# - Evaluate Goncharov polylogarithms by iterated integration.
# - Compare the closed form of the one-loop box function with its integral representation.
# - Verify integration-by-parts identities, and solve the canonical differential equation of the massless box.
#
# **Prerequisites.** Notebook 10 for numerical precision. This notebook leaves the tree amplituhedron and looks at the
# functions that loop amplitudes are made of.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. Symbolic identities here are `exact`; evaluations of transcendental functions are `numeric`, to a
# stated number of digits.

# %%
# %matplotlib inline
import mpmath
import sympy as sp
from IPython.display import Markdown, display

from amplituhedron.core import Status, ValidationError
from amplituhedron.integrals import (
    Symbol,
    T,
    alphabet,
    bloch_wigner,
    clip_last,
    compare_box,
    expand_letters,
    five_term_residual,
    goncharov_G,
    hpl,
    ibp_report,
    integrability_check,
    inversion_residual,
    is_integrable,
    known_box_solution,
    li,
    massless_box_system,
    phi_closed,
    reduce_tadpole,
    reflection_residual,
    residual_order_by_order,
    solve_numerically,
    symbol_li,
    symbol_log,
    symbol_of_rogers_five_term,
    symbol_product,
)
from amplituhedron.research import bibliography_markdown
from amplituhedron.viz import plot_box_function, plot_sweep

DIGITS = 30
mpmath.mp.dps = DIGITS + 10  # reference values in this notebook are computed with guard digits

# %% [markdown]
# ## 1. Polylogarithm identities
#
# The classical polylogarithm is $\mathrm{Li}_n(x) = \sum_{k \ge 1} x^k / k^n$. The dilogarithm satisfies
#
# - **reflection**: $\mathrm{Li}_2(x) + \mathrm{Li}_2(1 - x) = \tfrac{\pi^2}{6} - \log x\,\log(1 - x)$,
# - **inversion**: $\mathrm{Li}_2(x) + \mathrm{Li}_2(1/x) = -\tfrac{\pi^2}{6} - \tfrac12 \log^2(-x)$ for $x < 0$,
# - the **five-term relation**, cleanest for the Rogers dilogarithm
#   $L(x) = \mathrm{Li}_2(x) + \tfrac12 \log x \log(1 - x)$.
#
# Each residual below is the left side minus the right side, evaluated with 30 digits.

# %%
residuals = {
    "reflection at 0.3": reflection_residual(0.3, DIGITS),
    "inversion at -2.5": inversion_residual(-2.5, DIGITS),
    "five-term at (0.3, 0.4)": five_term_residual(0.3, 0.4, DIGITS),
}
mpmath.nstr(li(2, 0.5, DIGITS), 20), {name: mpmath.nstr(abs(value), 3) for name, value in residuals.items()}

# %% [markdown]
# A residual of $10^{-30}$ is strong evidence and remains `numeric`. The Bloch–Wigner function
# $D(z) = \operatorname{Im}\mathrm{Li}_2(z) + \arg(1 - z)\log|z|$ is the single-valued version of the dilogarithm; it is
# the volume of an ideal hyperbolic tetrahedron and vanishes on the real line.

# %%
mpmath.nstr(bloch_wigner(0.5 + 0.5j, DIGITS), 15), mpmath.nstr(abs(bloch_wigner(0.3, DIGITS)), 3)

# %% [markdown]
# ## 2. Symbols and integrability
#
# The **symbol** records the iterated $d\log$ structure of a polylogarithm and forgets constants
# [GoncharovEtAl2010]. If $dF = \sum_i F_i\, d\log a_i$ then $\mathcal{S}(F) = \sum_i \mathcal{S}(F_i) \otimes a_i$. So
#
# $$\mathcal{S}(\log x) = x, \qquad \mathcal{S}(\mathrm{Li}_n(x)) = -(1 - x) \otimes x \otimes \dots \otimes x .$$
#
# Letters multiply like logarithms: $a \otimes (b c) = a \otimes b + a \otimes c$. Products of functions become shuffles.

# %%
x, y = sp.symbols("x y")
symbol_li(2, x), symbol_li(3, x), symbol_product(symbol_log(x), symbol_log(y)), clip_last(symbol_li(3, x))

# %% [markdown]
# Not every formal sum of words is the symbol of a function. The **integrability condition** requires, for each pair
# of adjacent entries, that $\sum d\log a \wedge d\log b$ vanish. The word $x \otimes y$ alone fails it; its
# symmetrisation, the symbol of $\log x \log y$, passes.

# %%
(
    is_integrable(symbol_li(2, x)),
    is_integrable(Symbol({(x, y): 1})),
    is_integrable(Symbol({(x, y): 1, (y, x): 1})),
)

# %% [markdown]
# The five-term relation becomes a finite computation. The symbol of the five-term combination has ten words in
# composite letters; after splitting each letter into irreducible factors, everything cancels.

# %%
five_term = symbol_of_rogers_five_term()
expanded = expand_letters(five_term)
len(five_term.terms), [str(letter) for letter in alphabet(five_term)], expanded

# %% [markdown]
# The symbol vanishing proves the identity up to terms that the symbol cannot see: products with $\pi$ and constants.
# The numerical residual of section 1 fixes those. The two checks are complementary.

# %% [markdown]
# ## 3. Goncharov polylogarithms
#
# Multiple polylogarithms are iterated integrals with general letters,
#
# $$G(a_1, \dots, a_n; x) = \int_0^x \frac{dt}{t - a_1}\, G(a_2, \dots, a_n; t), \qquad G(; x) = 1 .$$
#
# They contain the classical ones, $G(1; x) = \log(1 - x)$ and $G(0, 1; x) = -\mathrm{Li}_2(x)$, and satisfy the shuffle
# product $G(a; x)\,G(b; x) = G(a, b; x) + G(b, a; x)$. The library evaluates them by numerical quadrature.

# %%
checks = {
    "G(1; 1/2) - log(1/2)": goncharov_G([1], 0.5, DIGITS) - mpmath.log(mpmath.mpf(1) / 2),
    "G(0, 1; 1/2) + Li2(1/2)": goncharov_G([0, 1], 0.5, DIGITS) + li(2, 0.5, DIGITS),
    "G(0, 0, 1; 1/2) + Li3(1/2)": goncharov_G([0, 0, 1], 0.5, DIGITS) + li(3, 0.5, DIGITS),
    "shuffle: G(2)G(3) - G(2,3) - G(3,2) at x = 1": goncharov_G([2], 1, DIGITS) * goncharov_G([3], 1, DIGITS)
    - goncharov_G([2, 3], 1, DIGITS)
    - goncharov_G([3, 2], 1, DIGITS),
    "H(0, 1; 1/2) - Li2(1/2)": hpl([0, 1], 0.5, DIGITS) - li(2, 0.5, DIGITS),
}
{name: mpmath.nstr(abs(value), 3) for name, value in checks.items()}

# %% [markdown]
# A limitation, reported by the library itself: weights that end in zero diverge at the base point and need shuffle
# regularisation, which is not implemented.

# %%
try:
    goncharov_G([1, 0], 0.5, DIGITS)
    regularisation = "evaluated"
except ValidationError as error:
    regularisation = str(error)
regularisation

# %% [markdown]
# ## 4. The box function
#
# The one-loop four-mass box integral is, up to a prefactor, the function of Usyukina and Davydychev
# [UsyukinaDavydychev1993],
#
# $$\Phi(x, y) = \frac{1}{\lambda}\Bigl[\,2\,\mathrm{Li}_2(-\rho x) + 2\,\mathrm{Li}_2(-\rho y) + \log(\rho x)\log(\rho y)
# + \log\frac{y}{x}\,\log\frac{1 + \rho y}{1 + \rho x} + \frac{\pi^2}{3}\Bigr],$$
#
# with $\lambda = \sqrt{(1 - x - y)^2 - 4 x y}$ and $\rho = 2 / (1 - x - y + \lambda)$. The same function has a
# one-parameter integral representation. The library evaluates both independently and compares.

# %%
comparison = compare_box(0.2, 0.3, 25)
fig = plot_box_function(resolution=40)
display(
    Markdown(
        f"**Status: {comparison.status.value}.** closed form {mpmath.nstr(comparison.value['closed'], 18)}, difference {mpmath.nstr(abs(comparison.value['difference']), 3)}"
    )
)

# %% [markdown]
# The empty band in the picture is where $\lambda^2 < 0$: there the closed form above does not apply as written. The
# square root $\lambda$ is the same discriminant that appears in the Schubert problem of four lines, the leading
# singularity of the box. The function is symmetric, $\Phi(x, y) = \Phi(y, x)$.

# %%
symmetry = phi_closed(0.2, 0.3, DIGITS) - phi_closed(0.3, 0.2, DIGITS)
points = [(0.05, 0.05), (0.1, 0.2), (0.2, 0.3), (0.05, 0.6)]
differences = [abs(compare_box(a, b, 25).value["difference"]) for a, b in points]
mpmath.nstr(abs(symmetry), 3), [mpmath.nstr(value, 3) for value in differences]

# %% [markdown]
# ## 5. Integration-by-parts identities
#
# Feynman integrals in dimensional regularisation satisfy linear relations from $\int d^d\ell\ \partial_\ell(\dots) = 0$
# [ChetyrkinTkachov1981]. For the Euclidean massive tadpole
# $T(a) = \int d^d\ell\,(\ell^2 + m^2)^{-a} \propto \dfrac{\Gamma(a - d/2)}{\Gamma(a)}\,(m^2)^{d/2 - a}$ they read
#
# $$(d - 2a)\,T(a) + 2 a\, m^2\, T(a + 1) = 0$$
#
# and reduce every $T(a)$ to the **master integral** $T(1)$.

# %%
d, m2 = sp.symbols("d m2")
reductions = {a: reduce_tadpole(a, d, m2) for a in (2, 3, 4)}
reductions

# %%
ibp = ibp_report(25)
display(Markdown(f"**Status: {ibp.status.value}.** residuals at non-integer parameters"))
{
    family: [mpmath.nstr(abs(value), 3) for value in values]
    for family, values in ibp.value["residuals"].items()
}

# %% [markdown]
# The reduction is exact algebra. The residuals test the identities themselves on the closed forms of the integrals,
# with Gamma functions at non-integer propagator powers, and are `numeric`.

# %% [markdown]
# ## 6. The $\epsilon$-form system of the massless box
#
# A basis of master integrals $f$ can often be chosen so that its differential equation is in **canonical form**
# [Henn2013],
#
# $$d f = \epsilon \sum_i A_i\, d\log l_i\; f,$$
#
# with constant matrices $A_i$ and letters $l_i$. For the massless box family in $x = t/s$ there are three masters and
# two letters, $x$ and $1 + x$. The letters are the alphabet of the symbol of the answer.

# %%
system = massless_box_system()
display(
    Markdown(
        f"letters: ${sp.latex(system.letters[0])}$ and ${sp.latex(system.letters[1])}$; integrable: {integrability_check(system)}"
    )
)
system.matrices

# %% [markdown]
# In canonical form the solution is found order by order in $\epsilon$ by integrating $d\log$'s: weight $n$ at order
# $\epsilon^n$. The known solution is substituted back and the residual of the equation is computed at each order.

# %%
solution = known_box_solution(2)
residual = residual_order_by_order(system, solution, 2)
solution, residual

# %% [markdown]
# A numerical integration of the system at fixed $\epsilon$ is an independent check. The first master is
# $f_1 = -x^{-\epsilon}$ exactly, so its numerical transport from $x_0$ to $x_1$ can be compared without truncation.

# %%
epsilon_value, x0, x1 = 0.01, 1.0, 3.0
names = {symbol.name: symbol for expr in solution for symbol in sp.sympify(expr).free_symbols}
epsilon, box_x = names["epsilon"], names["x"]
start = [float(sp.sympify(expr).subs({epsilon: epsilon_value, box_x: x0})) for expr in solution]
end = solve_numerically(system, start, x0, x1, epsilon_value)
truncated = [float(sp.sympify(expr).subs({epsilon: epsilon_value, box_x: x1})) for expr in solution]
rows = [
    {"x": float(value), "f1": float(solve_numerically(system, start, x0, float(value), epsilon_value)[0])}
    for value in (1.5, 2.0, 2.5, 3.0)
]
fig = plot_sweep(rows, x="x", y="f1")
float(end[0]) + x1**-epsilon_value, [float(a - b) for a, b in zip(end, truncated, strict=True)]

# %% [markdown]
# The first component agrees with $-x^{-\epsilon}$ to the tolerance of the integrator. The others agree with the
# truncated series up to terms of the neglected order, $\epsilon^3 = 10^{-6}$.

# %% [markdown]
# ## Validation

# %%
assert all(abs(value) < mpmath.mpf(10) ** -25 for value in residuals.values())
assert abs(li(2, 0.5, DIGITS) - (mpmath.pi**2 / 12 - mpmath.log(2) ** 2 / 2)) < mpmath.mpf(10) ** -25
assert abs(bloch_wigner(0.3, DIGITS)) < mpmath.mpf(10) ** -25 and bloch_wigner(0.5 + 0.5j, DIGITS) > 0
assert symbol_li(2, x).terms == {(1 - x, x): -1}
assert is_integrable(symbol_li(2, x)) and is_integrable(symbol_li(3, x))
assert not is_integrable(Symbol({(x, y): 1})) and is_integrable(Symbol({(x, y): 1, (y, x): 1}))
assert len(five_term.terms) == 10 and not expanded.terms, "the symbol of the five-term combination vanishes"
assert is_integrable(five_term)
assert all(abs(value) < mpmath.mpf(10) ** -20 for value in checks.values())
assert regularisation.startswith("weights with trailing zeros")
assert comparison.status is Status.NUMERIC and abs(comparison.value["difference"]) < mpmath.mpf(10) ** -18
rho = 2 / (1 - mpmath.mpf("0.2") - mpmath.mpf("0.3") + mpmath.sqrt(mpmath.mpf("0.25") - mpmath.mpf("0.24")))
by_formula = (
    2 * mpmath.polylog(2, -rho / 5)
    + 2 * mpmath.polylog(2, -3 * rho / 10)
    + mpmath.log(rho / 5) * mpmath.log(3 * rho / 10)
    + mpmath.log(mpmath.mpf(3) / 2) * mpmath.log((1 + 3 * rho / 10) / (1 + rho / 5))
    + mpmath.pi**2 / 3
) / mpmath.sqrt(mpmath.mpf("0.01"))
assert abs(by_formula - phi_closed("0.2", "0.3", DIGITS)) < mpmath.mpf(10) ** -25, "the formula in the text"
assert abs(symmetry) < mpmath.mpf(10) ** -25 and all(value < mpmath.mpf(10) ** -15 for value in differences)
assert sp.simplify(reductions[2] + (d - 2) * T(1) / (2 * m2)) == 0
assert sp.simplify(reductions[3] - (d - 4) * (d - 2) * T(1) / (8 * m2**2)) == 0
assert all(
    abs(value) < mpmath.mpf(10) ** -15 for values in ibp.value["residuals"].values() for value in values
)
assert [str(letter) for letter in system.letters] == ["x", "x + 1"] and integrability_check(system)
assert all(entry == 0 for row in residual for entry in row), (
    "the solution satisfies the equation through order 2"
)
assert abs(float(end[0]) + x1**-epsilon_value) < 1e-8
assert all(abs(float(a - b)) < 1e-4 for a, b in zip(end, truncated, strict=True))
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Functional equations of the dilogarithm, and the symbol calculus of [GoncharovEtAl2010].
# - The closed form of the box function [UsyukinaDavydychev1993].
# - Integration-by-parts identities [ChetyrkinTkachov1981] and canonical differential equations [Henn2013].
#
# **Exact computations**
#
# - The symbol of the five-term combination vanishes identically after factoring its letters.
# - Tadpole reductions to the master integral, as rational functions of $d$ and $m^2$.
# - The $\epsilon$-form system is integrable, and the known solution satisfies it through order $\epsilon^2$.
#
# **Numerical evidence**
#
# - Three dilogarithm identities hold to better than $10^{-25}$, and five Goncharov identities to better than
#   $10^{-20}$ (`numeric`).
# - The closed form and the integral representation of the box function agree to better than $10^{-15}$ at five
#   points.
# - Numerical integration of the system reproduces $f_1 = -x^{-\epsilon}$ to $10^{-8}$.
#
# **Limitations and open questions**
#
# - Goncharov polylogarithms with trailing zeros are not supported, and evaluation is restricted to real arguments
#   where the integration path meets no letter.
# - A symbol that vanishes proves an identity only modulo constants times lower-weight functions.
# - Which alphabets occur for amplitudes with many legs is an open research question; for six and seven points the
#   letters are cluster coordinates of $\mathrm{Gr}(4, n)$ [GoldenEtAl2014], the subject of the next notebook.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "GoncharovEtAl2010",
                "UsyukinaDavydychev1993",
                "ChetyrkinTkachov1981",
                "Henn2013",
                "GoldenEtAl2014",
            ]
        )
    )
)

# %% [markdown]
# ---
# Previous: [15 · Momentum twistors and scattering kinematics](15_momentum_twistors_kinematics.ipynb) ·
# Next: [17 · Cluster algebras and amplituhedron connections](17_cluster_algebras.ipynb)
