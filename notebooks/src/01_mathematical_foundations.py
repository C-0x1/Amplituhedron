# %% [markdown]
# # 01 · Mathematical foundations
#
# **Objectives**
#
# - State the definitions the laboratory is built on: Plücker coordinates, the positive Grassmannian, positroid cells and the amplituhedron.
# - Compute every object exactly on small examples.
# - Work through the map $Y = C\,Z$ once, by hand and by machine, including its brackets.
#
# **Prerequisites.** Linear algebra (determinants, row space). No physics is needed.
#
# **Status legend.** Every result in these notebooks carries one of these labels.
#
# | Label | Meaning |
# | --- | --- |
# | `theorem` | Follows from a published theorem, applied within its hypotheses. |
# | `exact` | Computed in exact rational arithmetic; no rounding is involved. |
# | `certified` | Numerical, with a rigorous error enclosure. |
# | `numeric` | Floating point, with no guarantee. |
# | `experimental` | Evidence from finitely many samples. |
# | `conjectural` | Depends on an unproven statement, which is named. |

# %%
# %matplotlib inline
from fractions import Fraction

from IPython.display import Markdown, display

from amplituhedron.core import Status, get_config
from amplituhedron.grassmannian import (
    canonical_form,
    classify,
    count_minors,
    grassmannian_dimension,
    maximal_minors,
    moment_matrix,
    positivity_report,
    same_point,
    three_term_violations,
)
from amplituhedron.positroids import count_cells
from amplituhedron.research import bibliography_markdown, explain_topic, list_topics
from amplituhedron.tree import (
    all_brackets,
    boundary_brackets,
    bracket,
    bracket_from_expansion,
    explain_positivity,
    image_point,
    membership_report,
    moment_curve_data,
)
from amplituhedron.viz import plot_minor_signs, plot_polygon

[status.value for status in Status]

# %% [markdown]
# ## 1. Definitions from the laboratory
#
# The library keeps a small glossary. Each entry has a definition, a runnable example and its references, so a definition
# in a notebook is never a paraphrase that can drift from the code.

# %%
list_topics()

# %%
for topic in ("plucker coordinates", "positroid cell", "amplituhedron", "sign flips"):
    display(explain_topic(topic))

# %% [markdown]
# ## 2. The Grassmannian and its Plücker coordinates
#
# The Grassmannian $\mathrm{Gr}(k, n)$ is the set of $k$-dimensional subspaces of $\mathbb{R}^n$. A point is the row space of a
# full-rank $k \times n$ matrix $C$, and $C$ and $g\,C$ give the same point for every $g \in GL_k$. Its dimension is $k(n-k)$.
#
# For a $k$-subset $I$ of the columns, the **Plücker coordinate** $p_I(C)$ is the maximal minor of $C$ on the columns $I$.
# Under $C \mapsto g\,C$ every $p_I$ is multiplied by $\det g$, so the vector $(p_I)$ is a point of projective space.

# %%
C = moment_matrix([1, 2, 3, 4], 2)
display(
    Markdown(
        f"$\\dim \\mathrm{{Gr}}(2,4) = {grassmannian_dimension(2, 4)}$, with ${count_minors(4, 2)}$ Plücker coordinates."
    )
)
C

# %%
minors = maximal_minors(C)
{subset: str(value) for subset, value in minors.items()}

# %% [markdown]
# Two matrices are the same point exactly when their row spaces agree. The reduced row echelon form is a canonical
# representative, and the Plücker coordinates change by one common factor.

# %%
g_C = [[2 * a + b for a, b in zip(C[0], C[1], strict=True)], [a + b for a, b in zip(C[0], C[1], strict=True)]]
ratios = {maximal_minors(g_C)[subset] / minors[subset] for subset in minors}
same_point(C, g_C), canonical_form(C) == canonical_form(g_C), ratios

# %% [markdown]
# The Plücker coordinates are not independent. For $\mathrm{Gr}(2, 4)$ there is one **three-term relation**,
#
# $$p_{13}\,p_{24} = p_{12}\,p_{34} + p_{14}\,p_{23}.$$

# %%
lhs = minors[(1, 3)] * minors[(2, 4)]
rhs = minors[(1, 2)] * minors[(3, 4)] + minors[(1, 4)] * minors[(2, 3)]
lhs, rhs, three_term_violations(minors, 4, 2)

# %% [markdown]
# ## 3. The positive Grassmannian on small examples
#
# A point is **totally positive** when all its Plücker coordinates are non-zero with one common sign, and **totally
# nonnegative** when the non-zero ones share a sign. The totally nonnegative points form $\mathrm{Gr}_{\ge 0}(k, n)$
# [Postnikov2006]. The sign convention is projective: $C$ and $-C$ are the same point.
#
# The moment-curve matrix above has Vandermonde minors $p_{ij} = t_j - t_i > 0$, so it is totally positive.

# %%
report = positivity_report(C)
report.value["classification"], report.status.value

# %%
fig = plot_minor_signs(C)

# %% [markdown]
# A matrix with a minor of the wrong sign is not a point of the positive Grassmannian. The report names the violating
# minors rather than only saying "no".

# %%
not_positive = [[1, 0, 1, 0], [0, 1, 0, 1]]
bad = positivity_report(not_positive)
classify(not_positive).value, bad.value["violations"]

# %% [markdown]
# Setting some minors to zero gives the boundary. The pattern of vanishing minors decomposes $\mathrm{Gr}_{\ge 0}(k,n)$
# into **positroid cells**, each a ball. $\mathrm{Gr}_{\ge 0}(2, 4)$ has $33$ cells.

# %%
boundary_point = [[1, 1, 0, 0], [0, 0, 1, 1]]
classify(boundary_point).value, count_cells(2, 4)

# %% [markdown]
# ## 4. Notation
#
# | Symbol | Meaning | In the library |
# | --- | --- | --- |
# | $n$ | number of external points (particles) | `AmplituhedronParams.n` |
# | $k$ | rank of $C$; helicity sector N$^k$MHV | `AmplituhedronParams.k` |
# | $m$ | dimension parameter; $m = 4$ is physics | `AmplituhedronParams.m` |
# | $C$ | $k \times n$ matrix, a point of $\mathrm{Gr}_{\ge 0}(k,n)$ | `grassmannian` |
# | $p_I(C)$ | Plücker coordinate on columns $I$ | `maximal_minors` |
# | $Z$ | $n \times (k+m)$ external data with positive maximal minors | `tree.moment_curve_data` |
# | $Y = C\,Z$ | point of the amplituhedron in $\mathrm{Gr}(k, k+m)$ | `tree.image_point` |
# | $\langle Y\, a_1 \dots a_m\rangle$ | $\det$ of the rows of $Y$ stacked on $Z_{a_1}, \dots, Z_{a_m}$ | `tree.bracket` |
# | $\mathcal{A}_{n,k,m}(Z)$ | the tree amplituhedron, the image of $\mathrm{Gr}_{\ge 0}(k,n)$ | `tree` |
#
# Labels are 1-based throughout, as in the literature.

# %% [markdown]
# ## 5. A worked example of $Y = C\,Z$
#
# Take $n = 5$, $k = 2$, $m = 2$. The external data $Z$ is a $5 \times 4$ matrix with positive maximal minors; the moment
# curve $Z_a = (1, a, a^2, a^3)$ is the standard choice. The amplituhedron $\mathcal{A}_{n,k,m}(Z)$ is the image of
# $\mathrm{Gr}_{\ge 0}(k, n)$ under $C \mapsto Y = C\,Z$ [ArkaniHamedTrnka2014].

# %%
Z = moment_curve_data([1, 2, 3, 4, 5], 4)
C5 = moment_matrix([1, 2, 3, 4, 5], 2)
point = image_point(C5, Z)
Y = point.value
display(Markdown(f"**Status: {point.status.value}.** Method: {point.provenance.method}."))
Y

# %% [markdown]
# By hand: the first row of $C$ is $(1,1,1,1,1)$, so the first row of $Y$ is the sum of the rows of $Z$, namely
# $(5,\ 15,\ 55,\ 225)$. The second row weights row $a$ by $a$.
#
# The **brackets** $\langle Y\,a\,b\rangle$ are $4 \times 4$ determinants. For $m = 2$ the boundary brackets are
# $\langle Y\, i\, i{+}1\rangle$ and $(-1)^{k-1}\langle Y\, n\, 1\rangle$; they are positive in the interior.

# %%
{labels: str(value) for labels, value in boundary_brackets(Y, Z, 2).items()}

# %% [markdown]
# Positivity of these brackets is not an accident. By the Cauchy–Binet formula,
#
# $$\langle C Z,\ a\, b\rangle = \sum_{J} p_J(C)\ \langle J\, a\, b\rangle ,$$
#
# a sum over $k$-subsets $J$ with every term nonnegative when $C$ and $Z$ are positive and $a, b$ are adjacent.

# %%
print(explain_positivity(C5, Z, (1, 2)))

# %% [markdown]
# The **sign-flip test** decides membership from $Y$ and $Z$ alone, without knowing $C$. For $m = 2$ the sequence
# $\langle Y\,1\,2\rangle, \langle Y\,1\,3\rangle, \dots, \langle Y\,1\,n\rangle$ must change sign exactly $k$ times, and the
# boundary brackets must be positive. This is a theorem for $m = 2$ [ParisiShermanBennettWilliams2023].

# %%
membership = membership_report(Y, Z, 2)
display(Markdown(f"**Status: {membership.status.value}.** inside = {membership.value['inside']}"))
(
    [str(value) for value in membership.value["flip_sequence"]],
    membership.value["var"],
    membership.value["required_flips"],
)

# %% [markdown]
# ## 6. Moving a point along the moment curve
#
# For $k = 1$, $m = 2$ the amplituhedron is a convex polygon with vertices $Z_a = (1, t_a, t_a^2)$ on a parabola; here $t_a = -2, \dots, 2$. Move a
# point $Y(t) = (1, t, t^2)$ along the same parabola. The bracket with the edge $(i, i{+}1)$ is a Vandermonde determinant,
#
# $$\langle Y(t)\ i\ i{+}1\rangle = (t_i - t)\,(t_{i+1} - t)\,(t_{i+1} - t_i),$$
#
# which is negative exactly when $t_i < t < t_{i+1}$. A point of the curve strictly between two vertices is therefore
# outside the polygon: the polygon is the convex hull, and the curve is its extreme boundary.
#
# In a live session the next cell shows a slider. In the static build it draws one frame.

# %%
curve_ts = [-2, -1, 0, 1, 2]
polygon = moment_curve_data(curve_ts, 3)


def point_on_curve(t):
    """Draw the polygon with the point Y(t) and report the edge brackets."""
    exact_t = Fraction(t).limit_denominator(100)
    Y_t = [[1, exact_t, exact_t**2]]
    fig = plot_polygon(polygon, Y=Y_t)
    edges = {(i, i + 1): bracket(Y_t, polygon, (i, i + 1)) for i in range(1, 5)}
    negative = [edge for edge, value in edges.items() if value < 0]
    fig.axes[0].set_title(f"t = {exact_t}: negative edge brackets {negative}", fontsize=9)
    return fig


if get_config().static:
    point_on_curve(0.5)
else:
    import ipywidgets

    ipywidgets.interact(point_on_curve, t=ipywidgets.FloatSlider(value=0.5, min=-2.0, max=2.0, step=0.25))

# %% [markdown]
# ## Validation
#
# The key exact results of this notebook, asserted.

# %%
assert grassmannian_dimension(2, 4) == 4 and count_minors(4, 2) == 6
assert all(minors[(i, j)] == j - i for (i, j) in minors), "Vandermonde minors of the moment curve"
assert lhs == rhs and three_term_violations(minors, 4, 2) == []
assert report.value["classification"] == "totally-positive" and report.status is Status.EXACT
assert bad.value["violations"] == [((2, 3), Fraction(-1))]
assert count_cells(2, 4) == 33
assert Y[0] == [5, 15, 55, 225] and Y[1] == [15, 55, 225, 979]
assert boundary_brackets(Y, Z, 2) == {(1, 2): 180, (2, 3): 240, (3, 4): 240, (4, 5): 180, (5, 1): 240}
assert all(bracket_from_expansion(C5, Z, labels) == value for labels, value in all_brackets(Y, Z, 2).items())
assert membership.value["inside"] and membership.status is Status.THEOREM
for t in (Fraction(-3, 2), Fraction(1, 2), Fraction(7, 4)):
    for i in range(1, 5):
        t_i, t_next = curve_ts[i - 1], curve_ts[i]
        assert bracket([[1, t, t**2]], polygon, (i, i + 1)) == (t_i - t) * (t_next - t) * (t_next - t_i)
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - $\mathrm{Gr}_{\ge 0}(k,n)$ decomposes into positroid cells indexed by combinatorial objects [Postnikov2006].
# - For $m = 2$, the sign-flip description equals the amplituhedron [ParisiShermanBennettWilliams2023]; the flip
#   characterisation was introduced in [ArkaniHamedThomasTrnka2018] and [KarpWilliams2019].
#
# **Exact computations**
#
# - All minors, brackets and the point $Y$ above are rational numbers computed without rounding.
# - The Cauchy–Binet expansion reproduces every bracket of $Y$ term by term.
#
# **Numerical evidence**
#
# - None is needed here. The only floats are plot coordinates.
#
# **Open questions**
#
# - For $m = 4$ the equality of the sign-flip region and the amplituhedron is proved in special cases only; the library
#   labels $m = 4$ membership `conjectural`. Notebook 05 returns to this.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "Postnikov2006",
                "ArkaniHamedTrnka2014",
                "ArkaniHamedThomasTrnka2018",
                "KarpWilliams2019",
                "ParisiShermanBennettWilliams2023",
            ]
        )
    )
)

# %% [markdown]
# ---
# Next: [02 · Grassmannian matrix construction](02_grassmannian_construction.ipynb)
