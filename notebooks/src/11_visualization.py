# %% [markdown]
# # 11 · Interactive visualisation
#
# **Objectives**
#
# - Tour every family of plots in the library: matrices, combinatorics, geometry, forms, physics and clusters.
# - Use the interactive 3D figures, and see how each one states what it does *not* show.
# - Drive the dashboard without a browser.
# - Export figures reproducibly.
#
# **Prerequisites.** Notebooks 01 to 10 introduce the objects drawn here.
#
# **Status legend.** `theorem` · `exact` · `certified` · `numeric` · `experimental` · `conjectural`, as defined in
# notebook 01. A picture has no status of its own. The data behind each one is exact unless the caption says otherwise;
# the rendering is floating point.

# %%
# %matplotlib inline
import pathlib
import tempfile
from fractions import Fraction

import matplotlib.pyplot as plt
from IPython.display import HTML, Markdown, display

from amplituhedron.cluster import explore, rectangles_seed
from amplituhedron.core import AmplituhedronParams, get_config
from amplituhedron.grassmannian import moment_matrix, sample_positive
from amplituhedron.physics import positive_twistors
from amplituhedron.positroids import (
    PlabicGraph,
    closure_poset,
    enumerate_cells,
    le_of_affine,
    necklace_from_affine,
)
from amplituhedron.research import bibliography_markdown
from amplituhedron.tree import (
    apply,
    fan_triangulation,
    moment_curve_data,
    pca_projection,
    sample_images,
    standard_data,
)
from amplituhedron.viz import (
    COBALT,
    FOAM,
    INK,
    MIDNIGHT,
    PAPER,
    VERMILION,
    Dashboard,
    amplituhedron_explorer,
    animate_family,
    cloud_figure,
    contrast_ratio,
    export_all,
    export_figure,
    figure_metadata,
    frame_count,
    plot_adjoint_curve,
    plot_box_function,
    plot_canonical_function,
    plot_chord_diagram,
    plot_cyclic_polytope_3d,
    plot_exchange_graph,
    plot_hasse,
    plot_le_diagram,
    plot_matrix,
    plot_minor_signs,
    plot_minors_bar,
    plot_moment_curve,
    plot_necklace,
    plot_plabic,
    plot_point_cloud_2d,
    plot_polygon,
    plot_quiver,
    plot_triangulation,
    plot_twistor_configuration,
    polytope_figure,
    show,
    to_html,
)

# %% [markdown]
# ## 1. Design rules
#
# Every figure follows the same few rules, so that a reader learns them once.
#
# - **One palette.** Ink and cobalt on a paper surface, with vermilion reserved for what needs attention.
# - **Colour is never the only cue.** Signs are written as `+` and `−`, series are labelled, and the text colours meet
#   the WCAG contrast threshold of $4.5$. Vermilion, at about $3.5$ on paper, is meant for marks, where the threshold
#   is $3$.
# - **Projections say so.** Any picture of an object of more than three dimensions carries a disclaimer.

# %%
contrasts = {
    "ink on paper": contrast_ratio(INK, PAPER),
    "cobalt on paper": contrast_ratio(COBALT, PAPER),
    "foam on midnight": contrast_ratio(FOAM, MIDNIGHT),
    "vermilion on paper": contrast_ratio(VERMILION, PAPER),
}
{name: round(value, 2) for name, value in contrasts.items()}

# %% [markdown]
# ## 2. Matrices and minors

# %%
C = moment_matrix([1, 2, 4, 7, 11], 2)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
plot_matrix(C, title="a totally positive matrix", ax=axes[0])
plot_minor_signs(C, ax=axes[1])
plot_minors_bar(C, ax=axes[2])
fig.tight_layout()

# %% [markdown]
# ## 3. Combinatorics of positroid cells
#
# One cell of $\mathrm{Gr}_{\ge 0}(2, 5)$ in four languages: its Le-diagram, its plabic graph, the chord diagram of its
# permutation and its Grassmann necklace [Postnikov2006]. Below them, the closure poset of $\mathrm{Gr}_{\ge 0}(2, 4)$.

# %%
cell = enumerate_cells(2, 5)[9]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
plot_le_diagram(le_of_affine(cell), ax=axes[0])
plot_plabic(PlabicGraph.from_affine(cell), ax=axes[1])
plot_chord_diagram(cell, ax=axes[2])
plot_necklace(necklace_from_affine(cell), ax=axes[3])
fig.tight_layout()
cell.values, cell.dimension()

# %%
poset = closure_poset(2, 4)
fig = plot_hasse(poset, highlight=[enumerate_cells(2, 4)[0]])

# %% [markdown]
# ## 4. Geometry

# %%
polygon = moment_curve_data([-2, -1, 0, 1, 2], 3)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
plot_polygon(polygon, Y=[[1, Fraction(1, 3), 2]], ax=axes[0])
plot_triangulation(fan_triangulation(5, 2), 5, ax=axes[1])
fig.tight_layout()

# %%
params = AmplituhedronParams(n=6, k=2, m=2)
cloud_data = moment_curve_data([Fraction(j, 5) for j in (-5, -3, -1, 1, 3, 5)], 4)
cloud = sample_images(params, cloud_data, 400, seed=1, method="wide")
projection = pca_projection(cloud["coords"], 2)
fig = plot_point_cloud_2d(apply(projection, cloud["coords"]), "PCA from 4 chart coordinates to 2")

# %%
polytope_data = moment_curve_data([Fraction(j, 4) for j in range(-5, 7, 2)], 4)
fig = plot_cyclic_polytope_3d(polytope_data)

# %% [markdown]
# ## 5. Canonical forms and physics

# %%
fig = plot_canonical_function(polygon, resolution=90)

# %%
fig = plot_adjoint_curve(polygon)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
plot_twistor_configuration(positive_twistors(7), ax=axes[0])
plot_box_function(ax=axes[1], resolution=24)
fig.tight_layout()

# %% [markdown]
# ## 6. Cluster structure
#
# The rectangles seed of $\mathrm{Gr}(2, 5)$ as a quiver, and its exchange graph found by exhaustive mutation with exact
# numerical variables. The graph is a pentagon: five clusters, the triangulations of a pentagon [Scott2006]. This
# completes the picture of notebook 07, where square moves alone reached only two of them.

# %%
seed = rectangles_seed(sample_positive(2, 5, "bridge", seed=1).matrix)
graph = explore(seed)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
plot_quiver(seed.quiver, ax=axes[0])
plot_exchange_graph(graph, ax=axes[1])
fig.tight_layout()
len(graph.clusters), graph.complete

# %% [markdown]
# ## 7. Interactive 3D, with disclaimers
#
# The interactive figures are plotly objects. `show(static, interactive)` returns the static matplotlib figure when the
# configuration asks for static output, as in this build, and the interactive one in a live session. The interactive
# figure is constructed in both cases, so its content can be inspected here.

# %%
interactive_polytope = polytope_figure(polytope_data)
shown = show(lambda: plot_cyclic_polytope_3d(polytope_data), lambda: interactive_polytope)
type(shown).__name__, [trace.type for trace in interactive_polytope.data]

# %% [markdown]
# A three-dimensional polytope in an affine chart is the object itself. A cloud of points of a four-dimensional
# amplituhedron is not, and the figure carries the disclaimer as an annotation that survives export.

# %%
projection_3d = pca_projection(cloud["coords"], 3)
interactive_cloud = cloud_figure(apply(projection_3d, cloud["coords"]), "PCA from 4 chart coordinates to 3")
explorer_params = AmplituhedronParams(n=6, k=3, m=1)
explorer = amplituhedron_explorer(explorer_params, standard_data(explorer_params), count=150, seed=1)
for figure in (interactive_cloud, explorer):
    display(Markdown(f"> {figure.layout.annotations[0].text}"))
[trace.name for trace in explorer.data]

# %% [markdown]
# ## 8. The dashboard, headless
#
# `Dashboard` combines the controls, a picture, an experiment runner and a results panel in one widget. It is built to
# work without a front end: every action is a method, so it can be scripted and tested. In a live session
# `dashboard.show()` displays it.

# %%
dashboard = Dashboard(k=1, n=5, m=2, auto_refresh=False)
dashboard.math.count.value = 40
dashboard.refresh()
display(HTML(dashboard.banner.value))
display(dashboard.figure)
if not get_config().static:
    dashboard.show()
repr(dashboard), len(dashboard.output.outputs)

# %% [markdown]
# ## 9. Exporting figures
#
# `export_figure` chooses the format from the suffix. SVG output carries no creation date and uses a fixed hash salt, so
# exporting the same figure twice gives identical bytes, which keeps figures under version control quiet. Plotly
# figures are written as self-contained HTML.

# %%
folder = pathlib.Path(tempfile.mkdtemp())
figure = plot_polygon(polygon)
first = export_figure(figure, folder / "polygon_a.svg")
second = export_figure(figure, folder / "polygon_b.svg")
written = export_all(
    {"polygon": figure, "cloud": interactive_cloud}, folder / "all", formats=("png", "svg", "html")
)
page = to_html(explorer, folder / "explorer.html")
plt.close(figure)
first.read_bytes() == second.read_bytes(), sorted(path.name for path in written), page.stat().st_size > 1000

# %%
figure_metadata(interactive_cloud)

# %% [markdown]
# Animations are GIFs with one frame per parameter value.

# %%
animation = animate_family(
    lambda t: plot_moment_curve([0.0, t / 2, t]), [0.5, 1.0, 1.5, 2.0], folder / "curve.gif"
)
frame_count(animation)

# %% [markdown]
# ## Validation

# %%
assert (
    contrasts["ink on paper"] >= 4.5
    and contrasts["cobalt on paper"] >= 4.5
    and contrasts["foam on midnight"] >= 4.5
)
assert contrasts["vermilion on paper"] >= 3
assert cell.dimension() == le_of_affine(cell).dimension
assert poset.number_of_nodes() == 33
assert cloud["coords"].shape == (400, 4)
assert len(graph.clusters) == 5 and graph.complete
assert type(shown).__name__ == ("Figure" if get_config().static else type(interactive_polytope).__name__)
assert "Projection" in interactive_cloud.layout.annotations[0].text
assert "Projection" in explorer.layout.annotations[0].text and len(explorer.data) == 2
assert "projection" in dashboard.banner.value and len(dashboard.output.outputs) == 1
assert first.read_bytes() == second.read_bytes(), "SVG export is byte-reproducible"
assert sorted(path.name for path in written) == ["cloud.html", "polygon.png", "polygon.svg"]
assert "Projection" in (folder / "all" / "cloud.html").read_text(encoding="utf-8")
assert figure_metadata(interactive_cloud)["kind"] == "plotly"
assert frame_count(animation) == 4
print("all validation checks passed")

# %% [markdown]
# ## Observations
#
# **Theorems used**
#
# - The cluster structure of $\mathrm{Gr}(2, n)$: clusters are triangulations of an $n$-gon [Scott2006].
#
# **Exact computations**
#
# - The data behind every figure: matrices, cells, posets, the exchange graph with five clusters.
# - SVG exports of the same figure are byte-identical.
#
# **Numerical evidence**
#
# - All rendering, the principal-component projections and the heat maps are floating point (`numeric`).
#
# **Limitations**
#
# - Pictures of amplituhedra with $k\,m > 3$ are projections of finite samples. They can suggest structure and cannot
#   establish it; the disclaimers are part of the figures for that reason.
# - The interactive figures and the dashboard were exercised here without a browser. Their appearance in a live
#   session depends on the front end.

# %% [markdown]
# ## References

# %%
display(Markdown(bibliography_markdown(["Scott2006", "Postnikov2006"])))

# %% [markdown]
# ---
# Previous: [10 · Numerical validation and experiments](10_numerical_validation.ipynb) ·
# Next: [12 · Research results and analysis](12_research_analysis.ipynb)
