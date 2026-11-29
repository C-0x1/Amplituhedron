# %% [markdown]
# # 17 · Cluster algebras and amplituhedron connections
#
# **Objectives**
#
# - Mutate quivers and seeds, and see the Laurent phenomenon and the pentagon periodicity.
# - Identify the clusters of $\mathrm{Gr}(2, n)$ with triangulations of a polygon and the exchange graph with the
#   associahedron.
# - Build the rectangles seed of $\mathrm{Gr}(k, n)$ and count clusters by exhaustive mutation: $2, 5, 14, 42, 50$.
# - Test compatibility of cluster variables and cluster adjacency of symbols.
# - Read the face labels of a plabic graph as a cluster.
#
# **Prerequisites.** Notebooks 03 (the minimal positivity test), 07 (plabic graphs) and 16 (symbols).
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. The computations here are `exact`.

# %%
# %matplotlib inline
from itertools import combinations

import matplotlib.pyplot as plt
import sympy as sp
from IPython.display import Markdown, display

from amplituhedron.cluster import (
    Quiver,
    associahedron_graph,
    check_symbol_adjacency,
    cluster_count,
    compatibility_table,
    expected_counts,
    explore,
    flip,
    flip_is_plucker_relation,
    gr2n_compatible,
    hexagon_letters,
    is_finite_type,
    rectangles_quiver,
    rectangles_seed,
    rectangles_seed_symbolic,
    symbolic_seed,
    triangulations,
)
from amplituhedron.grassmannian import positivity_test_set, sample_positive
from amplituhedron.positroids import PlabicGraph, enumerate_cells, face_labels, square_faces, square_move
from amplituhedron.research import bibliography_markdown, explain_topic
from amplituhedron.viz import plot_exchange_graph, plot_plabic, plot_quiver, plot_triangulation

# %% [markdown]
# ## 1. Quivers and mutation
#
# A **seed** is a quiver with a variable $x_v$ at each vertex. **Mutation** at a vertex $v$ replaces $x_v$ by
#
# $$x_v' = \frac{\prod_{u \to v} x_u + \prod_{v \to w} x_w}{x_v}$$
#
# and changes the quiver by a fixed local rule. The **cluster variables** are all the variables reached by repeated
# mutation, and a cluster algebra is the algebra they generate [FominZelevinsky2002].

# %%
display(explain_topic("cluster mutation"))

# %% [markdown]
# For the quiver $1 \to 2$ the mutations alternate between the two vertices. Two things happen that are not obvious
# from the formula: every variable is a Laurent polynomial with positive coefficients, and after five steps the seed
# returns, with the two variables exchanged. This is the pentagon recurrence.

# %%
A2 = Quiver([[0, 1], [-1, 0]])
seed = symbolic_seed(A2)
history = [tuple(seed.variables)]
for step in range(5):
    seed = seed.mutate(A2.names[step % 2])
    history.append(tuple(sp.factor(variable) for variable in seed.variables))
history

# %%
distinct = {variable for pair in history for variable in pair}
x1, x2 = symbolic_seed(A2).variables
denominators = [sp.Poly(sp.fraction(sp.together(variable))[1], x1, x2) for variable in distinct]
A2.mutation_is_involution(1), len(distinct), all(denominator.is_monomial for denominator in denominators)

# %% [markdown]
# ## 2. Triangulations and the associahedron
#
# The coordinate ring of $\mathrm{Gr}(2, n)$ is a cluster algebra in which every cluster variable is a Plücker
# coordinate $p_{ij}$, a side or a diagonal of an $n$-gon [Scott2006]:
#
# - sides $p_{i\,i+1}$ are **frozen**: they are in every cluster and are never mutated;
# - a **cluster** is a triangulation, a maximal set of non-crossing diagonals;
# - a **mutation** flips one diagonal inside its quadrilateral, and the exchange relation is the three-term Plücker
#   relation $p_{ac}\,p_{bd} = p_{ab}\,p_{cd} + p_{ad}\,p_{bc}$ of notebook 01.

# %%
all_triangulations = triangulations(6)
first = all_triangulations[0]
diagonal = sorted(first)[0]
flipped = flip(first, diagonal, 6)
C = sample_positive(2, 6, "bridge", seed=1).matrix
fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
plot_triangulation([(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6)], 6, ax=axes[0])
plot_triangulation([(1, 2, 4), (2, 3, 4), (1, 4, 5), (1, 5, 6)], 6, ax=axes[1])
fig.tight_layout()
sorted(first), diagonal, sorted(flipped), flip_is_plucker_relation(first, diagonal, C)

# %% [markdown]
# The exchange graph, with a vertex for each triangulation and an edge for each flip, is the 1-skeleton of the
# **associahedron**. For the hexagon it has $14$ vertices, the Catalan number $C_4$, each of degree $3$.

# %%
graphs = {n: associahedron_graph(n) for n in (4, 5, 6, 7)}
{
    n: (
        graph.number_of_nodes(),
        graph.number_of_edges(),
        sorted({degree for _node, degree in graph.degree()}),
    )
    for n, graph in graphs.items()
}

# %%
exact_graph = explore(rectangles_seed(C))
fig = plot_exchange_graph(exact_graph)
len(exact_graph.clusters), len(exact_graph.variables), exact_graph.complete

# %% [markdown]
# The second computation knows nothing about polygons: it mutates the rectangles seed with exact rational values of
# the variables on one positive matrix, and counts the distinct clusters reached. It finds the same $14$ clusters and
# $9$ mutable variables, the nine diagonals of the hexagon.

# %% [markdown]
# ## 3. The rectangles seed
#
# For general $\mathrm{Gr}(k, n)$ an initial seed is given by the Plücker coordinates labelled by rectangles inside the
# $k \times (n-k)$ box, with a quiver of grid shape [Scott2006]. It has $k(n-k) + 1$ variables, of which $n$ are
# frozen. These are exactly the minors of the minimal positivity test of notebook 03: a cluster is a positivity test.

# %%
quiver = rectangles_quiver(2, 5)
fig = plot_quiver(quiver)
quiver.names, quiver.mutable(), rectangles_seed_symbolic(2, 5).variables

# %%
(
    sorted(positivity_test_set(2, 5)) == sorted(quiver.names),
    sorted(positivity_test_set(3, 6)) == sorted(rectangles_quiver(3, 6).names),
)

# %% [markdown]
# Why does one cluster suffice to test positivity? Every other cluster variable is obtained by mutations, and each
# mutation is subtraction-free. Positivity of one cluster therefore propagates to all cluster variables, and in finite
# type these include every Plücker coordinate.

# %% [markdown]
# ## 4. Cluster counts
#
# The cluster algebra of $\mathrm{Gr}(k, n)$ has finitely many clusters only for $k = 2$ and for
# $(k, n) = (3, 6), (3, 7), (3, 8)$ up to duality, of types $A_{n-3}$, $D_4$, $E_6$ and $E_8$ [Scott2006]. Exhaustive
# mutation from the rectangles seed reproduces the known numbers.

# %%
counts = {pair: cluster_count(*pair) for pair in ((2, 4), (2, 5), (2, 6), (2, 7), (3, 6))}
known = expected_counts()
rows = ["| $(k, n)$ | type | clusters found | known |", "| --- | --- | --- | --- |"]
types = {(2, 4): "$A_1$", (2, 5): "$A_2$", (2, 6): "$A_3$", (2, 7): "$A_4$", (3, 6): "$D_4$"}
rows += [f"| {pair} | {types[pair]} | {count} | {known[pair]} |" for pair, count in counts.items()]
display(Markdown("\n".join(rows)))
{pair: is_finite_type(*pair) for pair in ((2, 9), (3, 8), (3, 9), (4, 8))}

# %% [markdown]
# For $\mathrm{Gr}(4, 8)$, the case of eight-particle scattering, the cluster algebra is infinite. That is the
# algebraic shadow of the appearance of square roots, such as the $\lambda$ of the four-mass box in notebook 16.

# %% [markdown]
# ## 5. Compatibility and cluster adjacency
#
# Two cluster variables are **compatible** when some cluster contains both. In $\mathrm{Gr}(2, n)$ this means that the
# two diagonals do not cross. The table computed from the exchange graph and the table computed from the crossing rule
# agree in size: of the $\binom{9}{2} = 36$ pairs of diagonals of a hexagon, $\binom{6}{4} = 15$ cross.

# %%
letters = hexagon_letters()
mutable = letters["mutable"]
crossing_table = {frozenset(pair) for pair in combinations(mutable, 2) if gr2n_compatible(*pair)}
graph_table = compatibility_table(exact_graph)
(
    len(mutable),
    len(crossing_table),
    len(graph_table),
    gr2n_compatible((1, 3), (2, 4)),
    gr2n_compatible((1, 3), (3, 5)),
)

# %% [markdown]
# **Cluster adjacency** is an observed property of amplitudes: in the symbol of a planar $\mathcal{N} = 4$ amplitude,
# two letters appear next to each other only if they are compatible cluster variables
# [DrummondFosterGurdogan2018]. The alphabet itself consists of cluster coordinates [GoldenEtAl2014]. The check is a
# lookup in the table. Here it is run on two toy words in the $\mathrm{Gr}(2, 6)$ letters, one adjacent and one not.

# %%
allowed = check_symbol_adjacency([((1, 3), (1, 4), (1, 5)), ((1, 3), (3, 5))], crossing_table, mutable)
forbidden = check_symbol_adjacency([((1, 3), (2, 4))], crossing_table, mutable)
allowed, forbidden["adjacent"], list(forbidden["violations"])

# %% [markdown]
# The words above are illustrations, not symbols of amplitudes: the library does not contain loop amplitudes beyond the
# one-loop objects of notebook 16. What it provides is the test.

# %% [markdown]
# ## 6. Face labels of plabic graphs as clusters
#
# The connection to the amplituhedron story runs through plabic graphs. The faces of a reduced plabic graph of the top
# cell carry Plücker labels, and these labels form a cluster [Scott2006], [Postnikov2006]. A square move is a mutation.

# %%
top = enumerate_cells(2, 6)[0]
G = PlabicGraph.from_affine(top)
labels = face_labels(G, top)
diagonals = [label for label in labels if (label[1] - label[0]) % 6 not in (1, 5)]
fig = plot_plabic(G)
sorted(labels), sorted(diagonals), frozenset(diagonals) in set(all_triangulations)

# %%
moved = square_move(G, square_faces(G)[0])
moved_diagonals = [label for label in face_labels(moved, top) if (label[1] - label[0]) % 6 not in (1, 5)]
(
    sorted(moved_diagonals),
    frozenset(moved_diagonals) in set(all_triangulations),
    len(set(diagonals) ^ set(moved_diagonals)),
)

# %% [markdown]
# The six frozen labels are the sides of the hexagon and the three others are a triangulation. After a square move
# exactly one diagonal has changed: the move is a flip. The on-shell diagrams of [ArkaniHamedEtAl2016] are plabic graphs,
# and their face variables are cluster coordinates; this is the bridge from the positive Grassmannian to the symbol
# alphabets of the previous notebook.

# %% [markdown]
# ## Validation

# %%
assert history[0] == history[5][::-1], "five mutations of the A2 seed exchange the two variables"
assert len(distinct) == 5 and A2.mutation_is_involution(1) and A2.mutation_is_involution(2)
assert all(denominator.is_monomial for denominator in denominators), "Laurent phenomenon"
assert len(all_triangulations) == 14 and len(first) == 3
assert len(first & flipped) == 2 and flip_is_plucker_relation(first, diagonal, C)
assert all(
    flip_is_plucker_relation(triangulation, d, C)
    for triangulation in all_triangulations
    for d in triangulation
)
assert {n: graph.number_of_nodes() for n, graph in graphs.items()} == {4: 2, 5: 5, 6: 14, 7: 42}
assert graphs[6].number_of_edges() == 21 and {degree for _node, degree in graphs[7].degree()} == {4}
assert len(exact_graph.clusters) == 14 and len(exact_graph.variables) == 9 and exact_graph.complete
assert len(quiver.names) == 2 * 3 + 1 and len(quiver.mutable()) == 2
assert sorted(positivity_test_set(2, 5)) == sorted(quiver.names)
assert counts == {(2, 4): 2, (2, 5): 5, (2, 6): 14, (2, 7): 42, (3, 6): 50}
assert all(counts[pair] == known[pair] for pair in counts)
assert is_finite_type(3, 8) and not is_finite_type(3, 9) and not is_finite_type(4, 8)
assert len(crossing_table) == len(graph_table) == 21 == 36 - 15
assert allowed["adjacent"] and not forbidden["adjacent"]
assert len(labels) == 9 and frozenset(diagonals) in set(all_triangulations)
assert (
    frozenset(moved_diagonals) in set(all_triangulations) and len(set(diagonals) ^ set(moved_diagonals)) == 2
)
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - The Laurent phenomenon [FominZelevinsky2002].
# - The cluster structure of Grassmannians and its finite types [Scott2006].
# - Plabic graphs and their face labels [Postnikov2006].
#
# **Exact computations**
#
# - The pentagon recurrence of the $A_2$ seed, with five distinct Laurent polynomials.
# - Every flip of every triangulation of the hexagon is a three-term Plücker relation on a positive matrix.
# - Cluster counts $2, 5, 14, 42$ for $\mathrm{Gr}(2, n)$, $n = 4, \dots, 7$, and $50$ for $\mathrm{Gr}(3, 6)$, by
#   exhaustive mutation with exact variables.
# - $21$ compatible pairs among the nine diagonals of the hexagon, by two methods.
#
# **Numerical evidence**
#
# - None. Clusters are distinguished by the exact rational values of their variables on one matrix. Two different
#   cluster variables could in principle take equal values on a special matrix; the counts agree with the known ones,
#   which rules this out here.
#
# **Open questions**
#
# - Cluster adjacency of amplitudes is an observation with extensive evidence, not a theorem
#   [DrummondFosterGurdogan2018].
# - For infinite type, starting at $\mathrm{Gr}(4, 8)$, which finite sets of cluster variables and which algebraic
#   letters appear in amplitudes is a subject of current research.

# %% [markdown]
# ## References

# %%
display(
    Markdown(
        bibliography_markdown(
            [
                "FominZelevinsky2002",
                "Scott2006",
                "Postnikov2006",
                "ArkaniHamedEtAl2016",
                "GoldenEtAl2014",
                "DrummondFosterGurdogan2018",
            ]
        )
    )
)

# %% [markdown]
# ---
# Previous: [16 · Symbolic integration and differential equations](16_symbolic_integration_differential_equations.ipynb) ·
# Next: [18 · Singularities, factorisation and Landau analysis](18_singularities_factorization_landau.ipynb)
