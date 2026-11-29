# %% [markdown]
# # 05 · The amplituhedron map
#
# **Objectives**
#
# - Study the map $C \mapsto Y = C\,Z$ from the positive Grassmannian onto the amplituhedron: its dimensions, its
#   fibres and its brackets.
# - Expand brackets by the Cauchy–Binet formula and see why boundary brackets are positive.
# - Decide membership by sign flips for $m = 1, 2, 4$, and know exactly which of these decisions is a theorem.
# - Look at point clouds of the amplituhedron without forgetting that a picture is a projection.
#
# **Prerequisites.** Notebooks 01 to 04.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
from fractions import Fraction

from IPython.display import Markdown, display

from amplituhedron.core import AmplituhedronParams, PositivityError, Status
from amplituhedron.grassmannian import classify, dimension_report, sample_positive
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import (
    all_brackets,
    amplituhedron_map,
    apply,
    boundary_brackets,
    bracket_from_expansion,
    expand_bracket,
    explain_positivity,
    image_point,
    membership_report,
    moment_curve_data,
    pca_projection,
    sample_images,
    standard_data,
)
from amplituhedron.viz import (
    plot_boundary_brackets,
    plot_point_cloud_2d,
    plot_point_cloud_3d,
    plot_polygon,
    plot_sign_flip_regions,
)

# %% [markdown]
# ## 1. The map $Y = C\,Z$
#
# Fix positive external data $Z$, an $n \times (k+m)$ matrix. The **tree amplituhedron** is the image
#
# $$\mathcal{A}_{n,k,m}(Z) = \{\, Y = C\,Z \;:\; C \in \mathrm{Gr}_{\ge 0}(k, n) \,\} \subset \mathrm{Gr}(k, k+m)$$
#
# [ArkaniHamedTrnka2014]. The source has dimension $k(n-k)$ and the target $k\,m$, so for $n > k + m$ the map has
# positive-dimensional fibres.

# %%
params = AmplituhedronParams(n=6, k=2, m=2)
Z = standard_data(params)
C = sample_positive(2, 6, "bridge", seed=4).matrix
point = image_point(C, Z)
Y = point.value
dimensions = dimension_report(2, 6)
amplituhedron_dimensions = ", ".join(
    f"{d} for $m = {m}$" for m, d in dimensions["amplituhedron_dimension"].items()
)
display(
    Markdown(
        f"**Status: {point.status.value}.** $\\dim \\mathrm{{Gr}}(2,6) = {dimensions['grassmannian_dimension']}$; $\\dim \\mathcal{{A}}_{{6,2,m}}$ is {amplituhedron_dimensions}"
    )
)
Y

# %% [markdown]
# `image_point` checks its hypotheses: $C$ must be totally nonnegative of full rank and $Z$ positive. Only then is the
# statement "$Y$ is a point of the amplituhedron" true by definition, and labelled `theorem`.

# %%
C_swapped = [[row[1], row[0], *row[2:]] for row in C]
try:
    image_point(C_swapped, Z)
    refusal = "accepted"
except PositivityError as error:
    refusal = str(error)
classify(C_swapped).value, refusal

# %% [markdown]
# The converse needs care. Because the fibres are positive-dimensional, a matrix that is **not** positive can still map
# to a point of the amplituhedron: some other, positive, matrix has the same image. The unchecked product below lands
# inside. Membership is a property of $Y$, not of the representative $C$.

# %%
Y_from_swapped = amplituhedron_map(C_swapped, Z)
membership_report(Y_from_swapped, Z, 2).value["inside"]

# %% [markdown]
# ## 2. Brackets and the Cauchy–Binet expansion
#
# The bracket $\langle Y\,a_1 \dots a_m\rangle$ is the determinant of the $(k+m) \times (k+m)$ matrix with the rows of $Y$
# on top of $Z_{a_1}, \dots, Z_{a_m}$. Substituting $Y = C Z$ and expanding gives
#
# $$\langle C Z,\ a_1 \dots a_m\rangle \;=\; \sum_{J \in \binom{[n]}{k}} p_J(C)\ \langle J\ a_1 \dots a_m\rangle ,$$
#
# where $\langle J\ a_1 \dots a_m \rangle$ is a maximal minor of $Z$ with its rows in the order written.

# %%
terms = expand_bracket(C, Z, (3, 4))
[(J, str(p_J), str(z_minor)) for J, p_J, z_minor in terms]

# %%
print(explain_positivity(C, Z, (3, 4)))

# %% [markdown]
# For **adjacent** labels, moving $a, a{+}1$ into their sorted position among the rows $J$ costs an even number of
# transpositions, so every term is a product of two nonnegative numbers. That is the whole proof that
# $\langle Y\,i\,i{+}1\rangle \ge 0$ on the amplituhedron for $m = 2$; the same argument with two adjacent pairs gives
# $\langle Y\,i\,i{+}1\,j\,j{+}1\rangle \ge 0$ for $m = 4$. For non-adjacent labels the signs are mixed.

# %%
print(explain_positivity(C, Z, (1, 4)))

# %%
fig = plot_boundary_brackets(boundary_brackets(Y, Z, 2))

# %% [markdown]
# ## 3. Sign flips for $m = 1$
#
# Boundary brackets alone do not cut out the amplituhedron. The missing condition counts sign changes. For $m = 1$:
# $Y \in \mathrm{Gr}(k, k+1)$ lies in the amplituhedron exactly when the sequence
#
# $$\langle Y\,1\rangle,\ \langle Y\,2\rangle,\ \dots,\ \langle Y\,n\rangle$$
#
# has $k$ sign changes however the zeros are signed, $\overline{\mathrm{var}} = k$. This is a theorem [KarpWilliams2019].


# %%
def show_membership(result):
    """One line of Markdown for a membership report."""
    value = result.value
    sequence = ", ".join(str(entry) for entry in value["flip_sequence"])
    display(
        Markdown(
            f"**Status: {result.status.value}.** inside = `{value['inside']}`; flips {value['var']} of {value['required_flips']} required; sequence ({sequence})"
        )
    )


outside_C = [[1, 0, -1, 0, 0, 0], [0, 1, 0, 0, 0, 1]]
Z1 = standard_data(AmplituhedronParams(n=6, k=2, m=1))
inside_m1 = membership_report(image_point(C, Z1).value, Z1, 1)
outside_m1 = membership_report(amplituhedron_map(outside_C, Z1), Z1, 1)
show_membership(inside_m1)
show_membership(outside_m1)

# %% [markdown]
# ## 4. Sign flips for $m = 2$
#
# For $m = 2$ the conditions are: $\langle Y\,i\,i{+}1\rangle > 0$ for $i < n$, $(-1)^{k-1} \langle Y\,n\,1\rangle > 0$, and the
# sequence $\langle Y\,1\,2\rangle, \langle Y\,1\,3\rangle, \dots, \langle Y\,1\,n\rangle$ has exactly $k$ sign changes
# [ArkaniHamedThomasTrnka2018]. That these conditions describe the amplituhedron is a theorem
# [ParisiShermanBennettWilliams2023].

# %%
inside_m2 = membership_report(Y, Z, 2)
outside_m2 = membership_report(amplituhedron_map(outside_C, Z), Z, 2)
show_membership(inside_m2)
show_membership(outside_m2)
{labels: str(value) for labels, value in outside_m2.value["boundary_brackets"].items()}

# %% [markdown]
# The outside point fails twice: one flip instead of two, and boundary brackets of both signs. The brackets of $Y$ are
# defined up to the common sign of $\det g$ for $Y \to g\,Y$, so the test asks for one common sign, not for a fixed one.

# %% [markdown]
# For $k = 1$ the amplituhedron is a polygon and the flip count can be drawn over the whole plane. Inside there is
# exactly one flip. Outside, the count alone can also be one (the large region around the polygon drawn on top), which
# is why the boundary brackets are part of the test.

# %%
polygon = moment_curve_data([Fraction(j, 10) for j in (-14, -7, 0, 7, 14)], 3)
fig = plot_sign_flip_regions(polygon, 1, resolution=80)
plot_polygon(polygon, ax=fig.axes[0])

# %% [markdown]
# ## 5. Sign flips for $m = 4$
#
# For $m = 4$, the case of physics, the conditions are $\langle Y\,i\,i{+}1\,j\,j{+}1\rangle > 0$ (with the twisted sign
# when the pair $n, 1$ appears) and exactly $k$ sign changes in $\langle Y\,1\,2\,3\,i\rangle$, $i = 4, \dots, n$
# [ArkaniHamedThomasTrnka2018].
#
# Here the status changes. Every image $Y = C Z$ of a totally positive $C$ satisfies the conditions. That the conditions
# *characterise* the amplituhedron for all $n, k$ is not proved in general; the library labels every $m = 4$ decision
# `conjectural` and records the assumption in the provenance.

# %%
params4 = AmplituhedronParams(n=7, k=2, m=4)
Z4 = standard_data(params4)
C4 = sample_positive(2, 7, "bridge", seed=4).matrix
C4_swapped = [[row[1], row[0], *row[2:]] for row in C4]
inside_m4 = membership_report(image_point(C4, Z4).value, Z4, 4)
outside_m4 = membership_report(amplituhedron_map(C4_swapped, Z4), Z4, 4)
show_membership(inside_m4)
show_membership(outside_m4)
print(inside_m4.provenance.assumptions[0])

# %% [markdown]
# The three cases side by side:

# %%
table = ["| $m$ | sequence | status | reference |", "| --- | --- | --- | --- |"]
for m, result, sequence in (
    (1, inside_m1, r"$\langle Y\,i\rangle$"),
    (2, inside_m2, r"$\langle Y\,1\,i\rangle$"),
    (4, inside_m4, r"$\langle Y\,1\,2\,3\,i\rangle$"),
):
    table.append(
        f"| {m} | {sequence} | `{result.status.value}` | {', '.join(result.provenance.references)} |"
    )
display(Markdown("\n".join(table)))

# %% [markdown]
# ## 6. Point clouds, with their disclaimers
#
# Sampling positive matrices and mapping them gives a cloud of points of the amplituhedron. For $k = 2$, $m = 2$ the
# amplituhedron is four-dimensional, so any picture is a projection: it shows a shadow, it can hide holes and it can
# make separate points overlap. Each plot states this. The sampling law is not uniform either (notebook 02), so density
# in the picture is not volume.

# %%
cloud_data = moment_curve_data([Fraction(j, 5) for j in (-5, -3, -1, 1, 3, 5)], 4)
cloud = sample_images(params, cloud_data, 600, seed=1, method="wide")
projection = pca_projection(cloud["coords"], 2)
fig = plot_point_cloud_2d(
    apply(projection, cloud["coords"]),
    "PCA from 4 chart coordinates to 2",
    color_by=list(cloud["coords"][:, 0]),
)
display(
    Markdown(f"{projection.disclaimer} Explained variance: {projection.explained_variance:.3f} (`numeric`).")
)

# %%
params_3d = AmplituhedronParams(n=7, k=1, m=4)
data_3d = moment_curve_data([Fraction(j, 3) for j in range(-3, 4)], 5)
cloud_3d = sample_images(params_3d, data_3d, 600, seed=2, method="wide")
projection_3d = pca_projection(cloud_3d["coords"], 3)
fig = plot_point_cloud_3d(apply(projection_3d, cloud_3d["coords"]), "PCA from 4 chart coordinates to 3")

# %% [markdown]
# Every sampled point passes the exact membership test, as it must: this checks the sampler and the test against each
# other on 60 points, and says nothing about points that were not sampled.

# %%
checked = [membership_report(Y_sample, cloud_data, 2).value["inside"] for Y_sample in cloud["exact_Y"][:60]]
sum(checked), len(checked)

# %% [markdown]
# ## Validation

# %%
assert point.status is Status.THEOREM
assert dimensions["grassmannian_dimension"] == 8 and dimensions["amplituhedron_dimension"] == {
    1: 2,
    2: 4,
    4: 8,
}
assert classify(C_swapped).value == "not-positive" and refusal != "accepted"
assert membership_report(Y_from_swapped, Z, 2).value["inside"], (
    "a non-positive representative with an image inside"
)
assert all(bracket_from_expansion(C, Z, labels) == value for labels, value in all_brackets(Y, Z, 2).items())
assert all(p_J * z_minor >= 0 for _, p_J, z_minor in terms), (
    "adjacent labels: every Cauchy-Binet term is nonnegative"
)
assert any(p_J * z_minor < 0 for _, p_J, z_minor in expand_bracket(C, Z, (1, 4))), (
    "non-adjacent labels: mixed signs"
)
assert all(value > 0 for value in boundary_brackets(Y, Z, 2).values())
assert inside_m1.value["inside"] and inside_m1.status is Status.THEOREM
assert not outside_m1.value["inside"] and outside_m1.status is Status.THEOREM
assert inside_m2.value["inside"] and inside_m2.status is Status.THEOREM and inside_m2.value["var"] == 2
assert (
    not outside_m2.value["inside"]
    and len(set(map(lambda v: v > 0, outside_m2.value["boundary_brackets"].values()))) == 2
)
assert inside_m4.value["inside"] and inside_m4.status is Status.CONJECTURAL
assert not outside_m4.value["inside"] and outside_m4.status is Status.CONJECTURAL
assert "KarpWilliams2019" in inside_m1.provenance.references
assert "ParisiShermanBennettWilliams2023" in inside_m2.provenance.references
assert cloud["coords"].shape == (600, 4) and cloud_3d["coords"].shape == (600, 4)
assert "projection" in projection.disclaimer and "projection" in projection_3d.disclaimer
assert all(checked) and len(checked) == 60
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - $m = 1$: the amplituhedron is the set where $\overline{\mathrm{var}}(\langle Y\,i\rangle) = k$ [KarpWilliams2019].
# - $m = 2$: the sign-flip region equals the amplituhedron [ParisiShermanBennettWilliams2023], with the conditions of
#   [ArkaniHamedThomasTrnka2018].
# - Cauchy–Binet: boundary brackets are nonnegative on the amplituhedron for even $m$.
#
# **Exact computations**
#
# - Every bracket of $Y$ agrees with its Cauchy–Binet expansion, term by term.
# - A non-positive matrix $C$ whose image lies inside the $m = 2$ amplituhedron: membership belongs to $Y$, not to $C$.
# - All 60 sampled points tested pass the exact membership test.
#
# **Numerical evidence**
#
# - The point clouds, their principal components and the explained variance are floating point (`numeric`), and the
#   pictures are projections of four-dimensional sets.
#
# **Open questions**
#
# - For $m = 4$, whether the sign-flip conditions characterise the amplituhedron for all $n$ and $k$. Until that is
#   proved, every $m = 4$ membership decision of this library is `conjectural`. The related statement that BCFW cells
#   triangulate the $m = 4$ amplituhedron is proved in [EvenZoharLakrecTessler2021].

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "ArkaniHamedTrnka2014",
                "ArkaniHamedThomasTrnka2018",
                "KarpWilliams2019",
                "ParisiShermanBennettWilliams2023",
                "EvenZoharLakrecTessler2021",
            ]
        )
    )
)

# %% [markdown]
# ---
# Previous: [04 · Positive external data](04_external_data.ipynb) ·
# Next: [06 · Geometric boundary exploration](06_boundary_exploration.ipynb)
