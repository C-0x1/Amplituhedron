# %% [markdown]
# # 07 · Triangulations and cell decompositions
#
# **Objectives**
#
# - Enumerate the positroid cells of $\mathrm{Gr}_{\ge 0}(k, n)$ and read their f-vector.
# - Explore the closure poset and test its Eulerian property.
# - Index cells by Le-diagrams and by plabic graphs, and perform a square move.
# - Build the kermit triangulation of the $m = 2$ amplituhedron and locate points in it exactly.
# - Validate a tiling on samples, and say precisely what such a validation does and does not show.
#
# **Prerequisites.** Notebooks 01 to 06.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01.

# %%
# %matplotlib inline
from IPython.display import Markdown, display

from amplituhedron.core import AmplituhedronParams, Status
from amplituhedron.grassmannian import sample_positive
from amplituhedron.positroids import (
    PlabicGraph,
    boundary_cells,
    check_move_invariance,
    closure_poset,
    count_all_cells,
    count_cells,
    diamond_property,
    enumerate_cells,
    enumerate_le_diagrams,
    euler_characteristic,
    f_vector,
    face_labels,
    is_eulerian,
    le_of_affine,
    move_orbit,
    rank_generating_polynomial,
    square_faces,
    square_move,
)
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import (
    fan_triangulation,
    image_point,
    in_kermit_cell,
    kermit_affine,
    kermit_cells,
    kermit_coordinates,
    kermit_matrix,
    kermit_tiling,
    standard_data,
    triangulation_size,
    triangulation_size_provenance,
    validate_tiling,
)
from amplituhedron.viz import plot_f_vector, plot_hasse, plot_le_diagram, plot_plabic, plot_triangulation

# %% [markdown]
# ## 1. Enumeration and f-vectors
#
# The cells of $\mathrm{Gr}_{\ge 0}(k, n)$ are indexed by bounded affine permutations, equivalently by decorated
# permutations, Le-diagrams or Grassmann necklaces [Postnikov2006], [KnutsonLamSpeyer2013]. The library enumerates
# them and counts them by dimension; the generating function was found by Williams [Williams2005].

# %%
display(
    Markdown(
        f"$\\mathrm{{Gr}}_{{\\ge 0}}(2,4)$: {count_cells(2, 4)} cells; $(2,5)$: {count_cells(2, 5)}; $(3,6)$: {count_cells(3, 6)}. All ranks together for $n = 1, \\dots, 5$: {[count_all_cells(n) for n in range(1, 6)]}"
    )
)
fig = plot_f_vector(f_vector(2, 5))
f_vector(2, 4), f_vector(2, 5)

# %% [markdown]
# The alternating sum of the f-vector is $1$. This is forced by topology: the totally nonnegative Grassmannian is a
# closed ball [GalashinKarpLam2022], and its cell decomposition is a regular CW complex.

# %%
euler_characteristic(2, 4), euler_characteristic(2, 5), euler_characteristic(3, 6)

# %% [markdown]
# ## 2. The closure poset
#
# Cell $A$ lies below cell $B$ when $A \subset \overline{B}$. The poset is graded by dimension. It is **Eulerian**: the
# Möbius function of every interval is $(-1)^{\text{length}}$, a theorem of L. Williams (*Shelling totally nonnegative
# flag varieties*, 2007). In particular every interval of length two is a diamond, with exactly two cells in the
# middle. The cell below checks both properties directly for $\mathrm{Gr}_{\ge 0}(2, 4)$.

# %%
P = closure_poset(2, 4)
top = enumerate_cells(2, 4)[0]
fig = plot_hasse(P, highlight=[top])
P.number_of_nodes(), P.number_of_edges(), is_eulerian(P), diamond_property(P), rank_generating_polynomial(P)

# %% [markdown]
# The top cell of $\mathrm{Gr}_{\ge 0}(2, 4)$ has four boundaries of codimension one, one for each cyclically adjacent
# Plücker coordinate $p_{12}, p_{23}, p_{34}, p_{14}$ that can vanish alone.

# %%
[cell.values for cell in boundary_cells(top)]

# %% [markdown]
# ## 3. Le-diagrams
#
# Le-diagrams (notebook 02) index the same cells: there are as many Le-diagrams in the $k \times (n-k)$ rectangle as
# cells, and the number of ones is the dimension.

# %%
diagrams = enumerate_le_diagrams(2, 4)
three_dimensional = [cell for cell in enumerate_cells(2, 4) if cell.dimension() == 3]
fig = plot_le_diagram(le_of_affine(three_dimensional[0]))
(
    len(diagrams),
    sorted(diagram.dimension for diagram in diagrams)
    == sorted(cell.dimension() for cell in enumerate_cells(2, 4)),
)

# %% [markdown]
# ## 4. Plabic graphs and the square move
#
# A reduced **plabic graph** is a planar bicoloured graph in a disk. Its trip permutation is the decorated permutation
# of a cell, and its faces carry Plücker labels that form a cluster. The library builds one graph per cell from the
# bridge decomposition.

# %%
G = PlabicGraph.from_affine(top)
fig = plot_plabic(G)
G.counts(), G.trip_permutation(), G.is_reduced(), face_labels(G, top)

# %% [markdown]
# The **square move** exchanges the colours around a square face. It keeps the trip permutation, so the cell does not
# change, and it replaces one face label. For $\mathrm{Gr}(2, 4)$ it exchanges $p_{24}$ and $p_{13}$, the two sides of the
# three-term relation $p_{13}\,p_{24} = p_{12}\,p_{34} + p_{14}\,p_{23}$: a cluster mutation [Scott2006].

# %%
square = square_faces(G)[0]
G_moved = square_move(G, square)
before, after = set(face_labels(G, top)), set(face_labels(G_moved, top))
before - after, after - before, G_moved.trip_permutation() == G.trip_permutation(), check_move_invariance(G)

# %% [markdown]
# A limitation, stated plainly. The library implements the square move on trivalent squares only, without the
# contraction and expansion moves that prepare other faces. For $\mathrm{Gr}(2, 5)$ the cluster algebra has five
# clusters, the triangulations of a pentagon [Scott2006]; square moves alone, starting from the bridge graph, reach two.

# %%
top_25 = enumerate_cells(2, 5)[0]
orbit = move_orbit(PlabicGraph.from_affine(top_25), top_25)
len(orbit), len(move_orbit(G, top))

# %% [markdown]
# ## 5. Triangulations for $k = 1$
#
# A **triangulation** (or tiling) of an amplituhedron is a set of cells whose images are full-dimensional, have disjoint
# interiors and cover it. For the polygon, $k = 1$ and $m = 2$, the fan from vertex $1$ is the simplest example.

# %%
fan = fan_triangulation(6, 2)
fig = plot_triangulation(fan, 6)
fan

# %% [markdown]
# ## 6. The kermit triangulation for $m = 2$
#
# For $m = 2$ and any $k$ the **kermit** cells generalise the fan [ArkaniHamedThomasTrnka2018]. A cell is a choice of
# $2 \le i_1 < \dots < i_k \le n - 1$; row $r$ of its matrix is supported on columns $1, i_r, i_r + 1$, with entries
# $(-1)^{r-1}, x_r, y_r$ and $x_r, y_r > 0$. There are $\binom{n-2}{k}$ cells, and they triangulate
# $\mathcal{A}_{n,k,2}$ [BaoHe2019], [ParisiShermanBennettWilliams2023].

# %%
display(
    Markdown(
        f"**Status of the count: {triangulation_size_provenance(2).status.value}.** $\\binom{{4}}{{2}} = {triangulation_size(6, 2, 2)}$ cells for $n = 6$, $k = 2$"
    )
)
kermit_cells(6, 2)

# %%
M = kermit_matrix((2, 4), 6, xs=[2, 3], ys=[5, 7])
M, kermit_affine((2, 4), 6).values, kermit_affine((2, 4), 6).dimension()

# %% [markdown]
# Because each row has only three non-zero entries, the coordinates can be recovered from $Y$ by ratios of brackets.
# This gives an **exact locator**: for a point $Y$, solve for $(x_r, y_r)$ in each cell and check positivity.

# %%
params = AmplituhedronParams(n=6, k=2, m=2)
Z = standard_data(params)
Y_cell = image_point(M, Z).value
(
    kermit_coordinates(Y_cell, Z, (2, 4)),
    [cell for cell in kermit_cells(6, 2) if in_kermit_cell(Y_cell, Z, cell)],
)

# %%
Y_generic = image_point(sample_positive(2, 6, "wide", seed=8).matrix, Z).value
located = [cell for cell in kermit_cells(6, 2) if in_kermit_cell(Y_generic, Z, cell)]
xs, ys = kermit_coordinates(Y_generic, Z, located[0])
located, [round(float(x), 4) for x in xs], [round(float(y), 4) for y in ys]

# %% [markdown]
# ## 7. Validating a tiling on samples
#
# `validate_tiling` checks two things: every cell has a full-dimensional image, and each of many sampled interior
# points lies in exactly one cell. Every evaluation is exact, but the conclusion rests on finitely many points, so the
# status is `numeric`. A cell that received no sample point has not been tested at all, which is why the hits per cell
# are part of the report.

# %%
tiling = kermit_tiling(6, 2)
validation = validate_tiling(tiling, Z, samples=300, seed=1)
display(
    Markdown(
        f"**Status: {validation.status.value}.** coverage {validation.value['coverage']}, overlaps {validation.value['overlaps']}"
    )
)
dict(zip(kermit_cells(6, 2), validation.value["hits_per_cell"], strict=True))

# %% [markdown]
# A deliberately broken tiling shows what failure looks like: remove one cell and the coverage drops below one.

# %%
kept = [index for index, cell in enumerate(kermit_cells(6, 2)) if cell != (3, 4)]
broken = type(tiling)(
    cells=tuple(tiling.cells[index] for index in kept),
    params=params,
    name="kermit without (3, 4)",
    keys=tuple(tiling.keys[index] for index in kept),
    locate=tiling.locate,
)
broken_validation = validate_tiling(broken, Z, samples=300, seed=1)
broken_validation.value["coverage"], broken_validation.value["overlaps"]

# %% [markdown]
# ## Validation

# %%
assert count_cells(2, 4) == 33 and count_cells(2, 5) == 131 and count_cells(3, 6) == 883
assert f_vector(2, 4) == [6, 12, 10, 4, 1] and f_vector(2, 5) == [10, 30, 40, 30, 15, 5, 1]
assert [count_all_cells(n) for n in range(1, 6)] == [2, 5, 16, 65, 326]
assert euler_characteristic(2, 4) == euler_characteristic(2, 5) == euler_characteristic(3, 6) == 1
assert P.number_of_nodes() == 33 and is_eulerian(P) and diamond_property(P)
assert len(boundary_cells(top)) == 4
assert len(diagrams) == 33
assert G.trip_permutation() == (3, 4, 1, 2) and G.is_reduced() and G.counts()["faces"] == 5
assert before - after == {(2, 4)} and after - before == {(1, 3)}
assert check_move_invariance(G) and len(move_orbit(G, top)) == 2 and len(orbit) == 2
assert fan == [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6)]
assert len(kermit_cells(6, 2)) == triangulation_size(6, 2, 2) == 6
assert triangulation_size_provenance(2).status is Status.THEOREM
assert kermit_affine((2, 4), 6).dimension() == 4
assert kermit_coordinates(Y_cell, Z, (2, 4)) == ([2, 3], [5, 7])
assert [cell for cell in kermit_cells(6, 2) if in_kermit_cell(Y_cell, Z, cell)] == [(2, 4)]
assert len(located) == 1, "a generic interior point lies in exactly one kermit cell"
assert validation.status is Status.NUMERIC and validation.value["full_dimensional"]
assert validation.value["coverage"] == 1.0 and validation.value["overlaps"] == 0.0
assert all(hits > 0 for hits in validation.value["hits_per_cell"]), (
    "every cell was tested by at least one sample"
)
assert broken_validation.value["coverage"] < 1.0 and broken_validation.value["overlaps"] == 0.0
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - Cells of the positive Grassmannian and their indexing [Postnikov2006], [KnutsonLamSpeyer2013]; their enumeration
#   [Williams2005]; the ball property [GalashinKarpLam2022].
# - The kermit cells triangulate the $m = 2$ amplituhedron [BaoHe2019], [ParisiShermanBennettWilliams2023].
# - Square moves are cluster mutations of Plücker coordinates [Scott2006].
#
# **Exact computations**
#
# - f-vectors, Euler characteristics, the Eulerian and diamond properties of the poset of $\mathrm{Gr}_{\ge 0}(2, 4)$.
# - The kermit coordinates of a point, recovered exactly from $Y$ and $Z$.
#
# **Numerical evidence**
#
# - On 300 sampled interior points of $\mathcal{A}_{6,2,2}$, each point lies in exactly one kermit cell and every cell
#   is hit (`numeric`: exact evaluations, finitely many points).
# - Removing one cell lowers the coverage, so the test can fail.
#
# **Open questions and limitations**
#
# - Only square moves on trivalent squares are implemented; the full move-equivalence class of a plabic graph is not
#   explored.
# - For $m = 4$ the BCFW cells triangulate the amplituhedron [EvenZoharLakrecTessler2021]. A classification of
#   all tilings for $m = 4$ is not known.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "Postnikov2006",
                "KnutsonLamSpeyer2013",
                "Williams2005",
                "GalashinKarpLam2022",
                "Scott2006",
                "ArkaniHamedThomasTrnka2018",
                "BaoHe2019",
                "ParisiShermanBennettWilliams2023",
                "EvenZoharLakrecTessler2021",
            ]
        )
    )
)

# %% [markdown]
# ---
# Previous: [06 · Geometric boundary exploration](06_boundary_exploration.ipynb) ·
# Next: [08 · Canonical forms](08_canonical_forms.ipynb)
