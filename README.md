<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/figures/hero.png">
    <img src="docs/_static/figures/hero_light.png" alt="The wordmark Amplituhedron in dark blue on a pale background, beside a cloud of blue points" width="100%">
  </picture>
</p>

<h1 align="center">Amplituhedron</h1>

<p align="center">
  <b>A computational laboratory for positive geometry and scattering amplitudes.</b><br>
  <sub>Positive Grassmannians, positroids, amplituhedra and canonical forms, in exact arithmetic, with a status label on every result.</sub>
</p>

<p align="center">
  <a href="https://github.com/OWNER/Amplituhedron/actions/workflows/ci.yml"><img src="https://github.com/OWNER/Amplituhedron/actions/workflows/ci.yml/badge.svg" alt="Workflow status"></a>
  <img src="https://img.shields.io/badge/python-3.11%20to%203.14-1F5BFF?labelColor=0A1430" alt="Python 3.11 to 3.14">
  <img src="https://img.shields.io/badge/licence-MIT-22D3EE?labelColor=0A1430" alt="Licence: MIT">
  <img src="https://img.shields.io/badge/arithmetic-exact-1F5BFF?labelColor=0A1430" alt="Exact arithmetic">
  <img src="https://img.shields.io/badge/typing-mypy-1F5BFF?labelColor=0A1430" alt="Typed with mypy">
  <img src="https://img.shields.io/badge/lint-ruff-22D3EE?labelColor=0A1430" alt="Linted with ruff">
  <img src="https://img.shields.io/badge/notebooks-22-1F5BFF?labelColor=0A1430" alt="22 notebooks">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#engines-at-a-glance">Engines</a> ·
  <a href="#notebooks">Notebooks</a> ·
  <a href="#assistant">Assistant</a> ·
  <a href="#interfaces">Interfaces</a> ·
  <a href="#scientific-integrity">Integrity</a> ·
  <a href="#citing">Cite</a>
</p>

<p align="center"><img src="docs/_static/figures/stats_strip.png" alt="A wide strip with five large numbers, each above a short label" width="100%"></p>

## What it is

**It computes.** Amplituhedron is a Python library and a set of research notebooks for the positive Grassmannian, its positroid cells, the tree amplituhedron, canonical forms of positive geometries, and the scattering amplitudes they encode. Minors, cells, brackets and canonical functions are computed over the rational numbers, so a sign is a sign and an identity holds exactly.

**It is for people who want to check things.** Students can follow the notebooks from the first definition to an amplitude. Researchers get exact reference values, a registry of experiments, a conjecture notebook that tests a claim and stores any counterexample, and export to LaTeX and computer-algebra systems.

**Its results say how far to trust them.** Every result carries a status label, from `theorem` to `conjectural`. Numerical results state their tolerance, projections say that they are projections, and every experiment records its seed and its environment so that it can be run again.

## Engines at a glance

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/matrix_heatmap.png" alt="A heat map of a 3 by 6 matrix with signed integer entries, beside twenty bars for its positive minors" width="100%">
<br><b>Positive Grassmannian</b><br>
<sub>Exact minors, Plücker coordinates and positivity tests over the rationals.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/hasse_gr24.png" alt="A Hasse diagram with five rows of dots joined by lines, one dot at the top and six at the bottom" width="100%">
<br><b>Positroid cells</b><br>
<sub>Every cell as a permutation, a necklace and a Le-diagram, with the closure order.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/plabic_top24.png" alt="A disk with four numbered boundary points joined to a square of two white and two black vertices, with a two-digit label in each of the five faces" width="100%">
<br><b>Plabic graphs</b><br>
<sub>Graphs built from bridge decompositions, with trips, face labels and square moves.</sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/polygon_fan.png" alt="A pentagon with numbered corners, cut into three shaded triangles by two diagonals from corner 1" width="100%">
<br><b>Amplituhedron</b><br>
<sub>The map Y = C Z, sign-flip membership and triangulations; for k = 1, m = 2 it is a polygon.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/form_heatmap.png" alt="A pentagon filled with a colour gradient that is light in the middle and dark along the edges" width="100%">
<br><b>Canonical forms</b><br>
<sub>Canonical functions of simplices, polygons and polytopes, computed exactly.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/pt_vs_bg.png" alt="A scatter plot with logarithmic axes whose points all lie on the diagonal, in five shades by particle number" width="100%">
<br><b>Amplitudes</b><br>
<sub>The Parke–Taylor formula checked against Berends–Giele recursion, R-invariants and soft limits.</sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/associahedron.png" alt="A planar graph whose fourteen nodes are small hexagons, each cut into triangles by three diagonals" width="100%">
<br><b>Cluster algebras</b><br>
<sub>Quivers, mutations and exchange graphs of Grassmannian cluster algebras.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/precision_sweep.png" alt="Four parallel falling lines on a logarithmic vertical axis, the lines for larger matrices higher up" width="100%">
<br><b>Numerics</b><br>
<sub>Adaptive precision, interval certification and cross-checks between independent algorithms.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/ai_architecture.png" alt="Five horizontal bands of labelled tiles stacked from providers at the top to features at the bottom" width="100%">
<br><b>Assistant</b><br>
<sub>An optional assistant that calls the laboratory's exact tools and labels every answer.</sub>
</td>
</tr>
</table>

<p align="center"><img src="docs/_static/figures/divider.png" alt="" width="100%"></p>

## Quick start

On Ubuntu 24.04 or newer:

```bash
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip git
git clone https://github.com/OWNER/Amplituhedron.git
cd Amplituhedron
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[all]"
amplituhedron verify
```

The last command is a self-test that needs no network. It ends with `SELF-TEST PASSED`.

### Sixty-second tour

```python
from amplituhedron import Lab
from amplituhedron.core import AmplituhedronParams
from amplituhedron.forms import canonical_function
from amplituhedron.positroids import count_cells

lab = Lab(AmplituhedronParams(n=5, k=2, m=2))
C = [[1, 0, -1, -2, -3], [0, 1, 2, 3, 4]]  # a 2 x 5 matrix with integer entries

report = lab.positivity(C)  # exact signs of all ten maximal minors
print("matrix:    ", report.classification, f"[{report.provenance.status.value}]")

cell = lab.cell(C)  # the positroid cell that contains C
print("cell:      ", cell.values, "of dimension", cell.dimension())
print("Gr(2, 5):  ", count_cells(2, 5), "positroid cells")

Z = lab.external_data()  # five points on the moment curve
Y = lab.point(C, Z)  # the image Y = C Z
verdict = lab.membership(Y, Z)  # sign-flip test for m = 2
print("Y = C Z:   ", [[int(v) for v in row] for row in Y])
print("membership:", "inside" if verdict.inside else "outside", f"[{verdict.provenance.status.value}]")

pentagon = [[1, t, t * t] for t in range(5)]
print("pentagon:  ", canonical_function((15, 40, 130), pentagon), "[exact]")
```

```text
matrix:     totally-positive [exact]
cell:       (3, 4, 5, 6, 7) of dimension 6
Gr(2, 5):   131 positroid cells
Y = C Z:    [[-5, -20, -70, -254], [10, 30, 100, 354]]
membership: inside [theorem]
pentagon:   13/18000 [exact]
```

The matrix is totally positive, so it lies in the top cell of the positive Grassmannian Gr(2, 5), which has dimension 6. Its image under the amplituhedron map passes the sign-flip test for m = 2, which is a theorem. The last line is the canonical function of a pentagon at one point, an exact rational number.

### See it move

<p align="center">
  <img src="docs/_static/figures/spin.gif" alt="A translucent blue polytope with eight vertices and cyan edges turning on a dark background" width="520">
</p>

<p align="center"><sub>
The amplituhedron for k = 1, m = 3 is a cyclic polytope: here the convex hull of eight points on the moment curve, drawn in the affine chart (t, 2t² − 1, 4t³ − 3t).<br>
A projection does not contain all information about a higher-dimensional object.
</sub></p>

<p align="center"><img src="docs/_static/figures/divider.png" alt="" width="100%"></p>

## Gallery

Every figure is drawn by the library from computed data: `python scripts/make_figures.py` renders them all again.

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/_static/figures/cyclic_polytope.png" alt="A three-dimensional solid with six numbered corners on a curve and eight translucent triangular faces" width="100%">
<br><b>A cyclic polytope in three dimensions</b><br>
<sub>The k = 1, m = 3 amplituhedron with six points is a cyclic polytope: the convex hull of six points on the moment curve.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/_static/figures/cloud_projection.png" alt="Two scatter plots of the same six hundred points with different shapes" width="100%">
<br><b>Two projections of a point cloud of the amplituhedron</b><br>
<sub>Six hundred sampled points of the four-dimensional amplituhedron with n = 6, k = 2, m = 2, shown in two different two-dimensional projections.</sub>
</td>
</tr>
</table>

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/_static/figures/pipeline.png" alt="Four cards joined by arrows: a row of numbers, a pentagon with a point, a shaded pentagon, a formula" width="100%">
<br><b>From a positive matrix to an amplitude in four steps</b><br>
<sub>The chain of constructions the library implements, drawn for k = 1 and m = 2, where the amplituhedron is a polygon: a positive matrix C, its image Y = C Z, the canonical form of the polygon, and the amplitude read from the form.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/_static/figures/architecture_layers.png" alt="Six stacked rows of labelled tiles, from Foundation at the bottom to Interfaces at the top" width="100%">
<br><b>The sub-packages in six layers</b><br>
<sub>The sub-packages of the library, grouped by role, with the number of public modules in each.</sub>
</td>
</tr>
</table>

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/_static/figures/feature_tiles.png" alt="Two rows of tiles, one per feature category, each with a count and a thin progress bar" width="100%">
<br><b>Catalogue features by category</b><br>
<sub>Every feature in the catalogue of the library, grouped by category, with the number implemented.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/_static/figures/sdk_surfaces.png" alt="Five cards, each with the name of an interface, an example call and the answer it returned" width="100%">
<br><b>Five interfaces to one library</b><br>
<sub>The same question, the number of cells of Gr(2, 5), asked through the Python SDK, the command line, the REST interface and the tool registry served over MCP.</sub>
</td>
</tr>
</table>

<p align="center"><img src="docs/_static/figures/engines_grid.png" alt="A grid of two rows and four columns of small plots, each with a name and a short description below" width="100%"></p>
<p align="center"><sub>Eight small plots, one for each mathematical engine of the library and drawn from that engine&#x27;s own results: minors, a closure poset, sampled points of an amplituhedron, a canonical form, cross-ratios, the box function, an exchange graph and a precision sweep.</sub></p>

<p align="center"><img src="docs/_static/figures/notebook_mosaic.png" alt="A mosaic of three rows and four columns of small plots, each with a two-digit number in its corner" width="100%"></p>
<p align="center"><sub>Twelve small plots on the topics of twelve of the research notebooks, each computed by the library calls that the notebook uses.</sub></p>

### By engine

**Grassmannian**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/moment_curve.png" alt="A rising space curve in three dimensions with six numbered points and thin lines to the base plane" width="100%">
<br><b>The moment curve</b><br>
<sub>The curve t -&gt; (t, t^2, t^3) with six sample points.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/minor_signs.png" alt="Two rows of ten tiles, each naming a minor with a plus sign or a zero; the second row has two zeros" width="100%">
<br><b>Signs of the maximal minors, inside and on the boundary</b><br>
<sub>The ten maximal minors of two points of the positive Grassmannian Gr(2, 5).</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/minimal_test.png" alt="Three panels, each with a steep curve for all minors and a nearly flat curve for the minimal test" width="100%">
<br><b>The minimal positivity test against all minors</b><br>
<sub>The number of maximal minors of a k x n matrix, and the number of minors in the minimal test of total positivity, k(n - k) + 1, for k = 2, 3, 4.</sub>
</td>
</tr>
</table>

**Positroids**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/cell_counts.png" alt="Three bar charts of cell counts against dimension, each bar labelled with its count" width="100%">
<br><b>Cells of three positive Grassmannians by dimension</b><br>
<sub>The f-vectors of the positive Grassmannians Gr(2, 4), Gr(2, 5) and Gr(3, 6): the number of positroid cells of each dimension.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/le_diagrams.png" alt="Five rows of small box diagrams filled with ones and zeros, from one diagram at the top to six below" width="100%">
<br><b>All Le-diagrams of Gr(2, 4)</b><br>
<sub>The 33 Le-diagrams that fit in a 2 x 2 box, one for each positroid cell of Gr(2, 4), grouped by the dimension of the cell.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/chord_diagrams.png" alt="Four circles with five numbered points each and curved arrows between the points" width="100%">
<br><b>Chord diagrams of four cells</b><br>
<sub>Four positroid cells of Gr(2, 5) drawn as chord diagrams of their bounded affine permutations: an arrow from i to f(i).</sub>
</td>
</tr>
</table>

**Plabic graphs**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/plabic_gallery.png" alt="Six disks in two rows, each with five numbered boundary points and a small graph of white and black vertices, with a short description beside each" width="100%">
<br><b>Plabic graphs of six cells of Gr(2, 5)</b><br>
<sub>Reduced plabic graphs of six positroid cells of Gr(2, 5), from the top cell of dimension 6 down to a cell of dimension 2.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/square_move.png" alt="Two disks side by side with the same graph and opposite vertex colours, joined by an arrow; the label of the central face differs" width="100%">
<br><b>A square move on a plabic graph</b><br>
<sub>A square move on the plabic graph of the top cell of Gr(2, 4): the colours of the four vertices of the square face are exchanged, and the label of that face changes from 24 to 13.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/trips.png" alt="Four copies of one graph in a disk, each with a different highlighted path between two boundary points" width="100%">
<br><b>Trips through a plabic graph</b><br>
<sub>The four trips through the plabic graph of the top cell of Gr(2, 4), one in each panel.</sub>
</td>
</tr>
</table>

**Amplituhedron**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/sign_flips.png" alt="Two bar charts with five signed bars each; the left one changes sign twice and the right one once" width="100%">
<br><b>Sign flips decide membership for m = 2</b><br>
<sub>The sequence of brackets of Y with 1 and i, for i from 2 to 6, for a point inside the amplituhedron with n = 6, k = 2, m = 2 and for a point outside it.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/kermit_coverage.png" alt="A scatter plot in six colours with a label on each group, beside a bar chart of six counts" width="100%">
<br><b>Sampled points coloured by kermit cell</b><br>
<sub>Six hundred sampled points of the amplituhedron with n = 6, k = 2, m = 2, each coloured by the kermit cell that contains it.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/degeneration.png" alt="A plot with logarithmic axes: one straight line falling to the lower left and four nearly level lines" width="100%">
<br><b>Boundary brackets along a collinear limit</b><br>
<sub>The five boundary brackets of a fixed point of the amplituhedron with n = 5, k = 2, m = 2 while the external point 3 slides onto point 2.</sub>
</td>
</tr>
</table>

**Canonical forms**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/adjoint_curve.png" alt="A pentagon with its five edge lines extended, five marked crossing points and an ellipse through them" width="100%">
<br><b>The adjoint curve of a pentagon</b><br>
<sub>The numerator of the canonical function of a pentagon is its adjoint, a polynomial of degree two.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/independence.png" alt="Two rows, each with a small triangulated pentagon and three horizontal bars that end at the same line" width="100%">
<br><b>Two triangulations with equal sums</b><br>
<sub>The canonical function of a pentagon at one interior point, computed from two different fan triangulations.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/residues.png" alt="A triangle with a formula beside each edge and the numbers plus one and minus one at each corner" width="100%">
<br><b>Residues of the canonical form of a triangle</b><br>
<sub>The canonical form of a triangle has a simple pole on each edge.</sub>
</td>
</tr>
</table>

**Amplitudes and kinematics**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/twistors.png" alt="Two plots of eight numbered points joined in order, one on a parabola and one on a steeper curve" width="100%">
<br><b>A positive configuration of momentum twistors</b><br>
<sub>Eight momentum twistors on the moment curve, drawn in two coordinate projections.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/r_invariants.png" alt="Two panels of six horizontal bars that start where the previous bar ends; both end at the same line" width="100%">
<br><b>R-invariants of the seven-point NMHV tree</b><br>
<sub>The seven-point NMHV tree amplitude as a sum of six R-invariants, written with reference label 1 and with reference label 2.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/soft_limit.png" alt="Three straight falling lines on logarithmic axes, with a dashed guide line of the same slope" width="100%">
<br><b>Convergence of the soft limit</b><br>
<sub>The relative error of the soft theorem for a six-gluon NMHV amplitude as one gluon becomes soft, for three random kinematic configurations.</sub>
</td>
</tr>
</table>

**Clusters and integrals**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/pentagon.png" alt="Five pentagons, each with two diagonals, arranged in a ring and joined by five labelled lines" width="100%">
<br><b>The exchange pentagon of Gr(2, 5)</b><br>
<sub>The five clusters of the Grassmannian Gr(2, 5), drawn as the five triangulations of a pentagon and joined in a cycle by flips.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/quiver_gr36.png" alt="A three by three grid of labelled nodes and one extra node, joined by arrows; four nodes are round and six are square" width="100%">
<br><b>The rectangles quiver of Gr(3, 6)</b><br>
<sub>The initial seed of the cluster algebra of the Grassmannian Gr(3, 6): ten Plucker coordinates labelled by rectangles, joined by the arrows of the quiver.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/landau.png" alt="A downward parabola crossing zero at two marked points, one hollow and one filled" width="100%">
<br><b>Landau polynomial of the bubble</b><br>
<sub>The leading Landau polynomial of the one-loop bubble with masses 1 and 2 as a function of the squared momentum s.</sub>
</td>
</tr>
</table>

**Numerics**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/certification.png" alt="A stack of two-coloured bars: the lower part shrinks from the full height to nothing from left to right" width="100%">
<br><b>Interval certification against input uncertainty</b><br>
<sub>The number of sampled positive matrices, out of forty, whose positivity is certified by interval arithmetic when every entry is known only to a given relative error.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/crossval.png" alt="Two plots: one line rising across a dashed tolerance line, and four lines of running times" width="100%">
<br><b>Independent determinant algorithms compared</b><br>
<sub>Four determinant algorithms applied to integer Hilbert matrices of size 4 to 10.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/scaling.png" alt="Two rising lines of points on logarithmic axes, one for measured time and one for a count" width="100%">
<br><b>Runtime scaling of batched minors</b><br>
<sub>Wall time of computing all maximal minors of one hundred 3 by n matrices in one batched call, for n from 8 to 24, with a fitted power law.</sub>
</td>
</tr>
</table>

**Research tools**

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/conjecture_lifecycle.png" alt="Four labelled boxes joined by arrows above a list of three statements with their paths" width="100%">
<br><b>Life cycle of a conjecture</b><br>
<sub>The four states of a conjecture in the conjecture notebook and the moves between them: open, supported by a test, refuted by a counterexample, or proved elsewhere with a reference.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/registry_timeline.png" alt="Eleven labelled rows, each with one short horizontal bar placed along a time axis, in three colours" width="100%">
<br><b>Experiments in a registry over time</b><br>
<sub>Eleven experiments of three kinds run one after the other and stored in a registry, drawn as bars on a time axis.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/sweep_heatmap.png" alt="A grid of three rows and five columns of tiles, darker towards the lower right, with a number in each" width="100%">
<br><b>A parameter sweep as a heat map</b><br>
<sub>The number of positroid cells of the positive Grassmannian Gr(k, n) for k from 1 to 3 and n from 4 to 8, from a sweep of fifteen stored experiments.</sub>
</td>
</tr>
</table>

<details>
<summary><b>More figures</b> (14 more, from the same engines)</summary>
<br>

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/float_vs_exact.png" alt="A rising line of points on logarithmic axes that follows a dashed guide and stops at relative error 1" width="100%">
<br><b>float64 minors against exact minors</b><br>
<sub>The relative error of the float64 value of a minor that equals s exactly, as s decreases along a path to the boundary.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/positivity_margin.png" alt="A straight falling line on logarithmic axes, with one marked point for each of thirteen values of s" width="100%">
<br><b>Distance to the boundary along a path</b><br>
<sub>The smallest non-zero scaled minor of a 2 x 4 matrix whose minor on columns 3 and 4 equals s, for s from 1 down to 1/4096.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/necklace.png" alt="A circle with six numbered positions, a three-element set beside each, and a short label on each arc" width="100%">
<br><b>A Grassmann necklace</b><br>
<sub>The Grassmann necklace of a six-dimensional positroid cell of Gr(3, 6): six subsets placed around a circle.</sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/bridge_ladder.png" alt="Four vertical strands joined by four horizontal bars, beside a list of permutations and a matrix" width="100%">
<br><b>Bridges of the top cell of Gr(2, 4)</b><br>
<sub>The bridge decomposition of the top cell of Gr(2, 4).</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/face_labels36.png" alt="A disk with six numbered boundary points, twelve vertices and a three-digit label in each of ten faces" width="100%">
<br><b>Face labels of the top cell of Gr(3, 6)</b><br>
<sub>The plabic graph of the top cell of Gr(3, 6) with its ten face labels.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/boundary_poset_slice.png" alt="One disk with a graph at the top, joined by four lines to four smaller disks below it" width="100%">
<br><b>The top cell of Gr(2, 4) and its boundaries</b><br>
<sub>The top cell of Gr(2, 4) with its four boundaries of codimension one, each drawn as a plabic graph.</sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/spurious_poles.png" alt="A pentagon with two dashed chords beside a plot of three curves with gaps and one smooth curve" width="100%">
<br><b>Spurious poles of a fan triangulation</b><br>
<sub>The three terms of the fan triangulation of a pentagon from vertex 1, along a vertical line that crosses the two chords of the fan.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/positivity_profile.png" alt="A curve with four vertical gaps; the stretch between the two middle gaps is shaded and lies above zero" width="100%">
<br><b>The canonical function along a line</b><br>
<sub>The canonical function of a pentagon along a horizontal line.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/cross_ratios.png" alt="A scatter plot filling a triangle below a dashed diagonal line, coloured by a third quantity" width="100%">
<br><b>Hexagon cross-ratios of positive kinematics</b><br>
<sub>The three dual-conformal cross-ratios u, v, w of six hundred sampled positive configurations of six momentum twistors.</sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/one_loop_slice.png" alt="An irregular coloured region on a blank background, light in the middle and dark along its border, with three marked points" width="100%">
<br><b>A slice of the one-loop MHV integrand</b><br>
<sub>The five-point one-loop MHV integrand on a plane of lines AB through three lines inside the one-loop amplituhedron.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/box_function.png" alt="A heat map on logarithmic axes with a curved blank band from the upper left to the lower right" width="100%">
<br><b>The Davydychev-Usyukina box function</b><br>
<sub>The box function of two variables on a logarithmic grid, from its closed form in dilogarithms.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/five_term.png" alt="Points falling along a straight dashed line on a logarithmic vertical axis" width="100%">
<br><b>The five-term identity at increasing precision</b><br>
<sub>The largest residual of the five-term identity of the Rogers dilogarithm over 25 points of the unit square, for working precisions from 15 to 120 digits.</sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="docs/_static/figures/conditioning.png" alt="A straight rising line of points on a logarithmic axis, crossing a dashed horizontal line near its end" width="100%">
<br><b>Condition numbers of Hilbert matrices</b><br>
<sub>The condition number of the Hilbert matrix of size 2 to 14 on a logarithmic axis, computed with fifty digits.</sub>
</td>
<td width="33%" valign="top">
<img src="docs/_static/figures/parallel.png" alt="Four pairs of bars of increasing height, one pair for each number of tasks" width="100%">
<br><b>Serial against parallel wall time</b><br>
<sub>Wall time of a seeded sweep of exact computations run serially and with a pool of worker processes, for four numbers of tasks.</sub>
</td>
<td width="33%"></td>
</tr>
</table>

</details>

<p align="center"><img src="docs/_static/figures/divider.png" alt="" width="100%"></p>

## What is inside

<p align="center"><img src="docs/_static/figures/module_map.png" alt="Horizontal bars, one per sub-package, sorted from largest to smallest, each labelled with its count" width="88%"></p>

| Sub-package | What it holds |
|---|---|
| [`ai`](src/amplituhedron/ai) | Optional AI research assistant: providers, grounded tools, copilots and machine-learning helpers |
| [`algebraic`](src/amplituhedron/algebraic) | Polynomial systems, Gröbner bases and numerical algebraic geometry |
| [`cli`](src/amplituhedron/cli) | Command-line interface |
| [`cluster`](src/amplituhedron/cluster) | Quivers, mutations and cluster structures of Grassmannians |
| [`core`](src/amplituhedron/core) | Core utilities: parameters, validation, exact linear algebra, configuration and feature tracking |
| [`experiments`](src/amplituhedron/experiments) | Reproducible experiments: configuration, runner, registry, sweeps and benchmarks |
| [`forms`](src/amplituhedron/forms) | Differential forms, residues and canonical forms of positive geometries |
| [`grassmannian`](src/amplituhedron/grassmannian) | Positive Grassmannian engine: matrices, minors, Plücker coordinates, positivity and parameterisations |
| [`hpc`](src/amplituhedron/hpc) | Vectorised, parallel and profiled computation |
| [`integrals`](src/amplituhedron/integrals) | Polylogarithms, symbols, integral identities, differential equations and Landau analysis |
| [`interop`](src/amplituhedron/interop) | Export to LaTeX and computer-algebra systems, and shareable research bundles |
| [`numerical`](src/amplituhedron/numerical) | Precision control, conditioning, error propagation, certification and cross-validation |
| [`physics`](src/amplituhedron/physics) | Kinematics, momentum twistors, scattering amplitudes and their identities |
| [`plugins`](src/amplituhedron/plugins) | Plugin interface and registry for external algorithms |
| [`positroids`](src/amplituhedron/positroids) | Positroid combinatorics: affine permutations, necklaces, Le-diagrams, plabic graphs and the cell poset |
| [`research`](src/amplituhedron/research) | References, theorems, conjectures, pattern discovery and report generation |
| [`sdk`](src/amplituhedron/sdk) | High-level Python SDK facade |
| [`server`](src/amplituhedron/server) | Optional REST API |
| [`tree`](src/amplituhedron/tree) | Tree amplituhedron: external data, the map Y = C Z, sign flips, boundaries, projections and tilings |
| [`viz`](src/amplituhedron/viz) | Static and interactive visualisation, dashboard and figure export |

## Feature catalogue

The catalogue lists every planned capability, and a feature counts as implemented when a module declares its identifier. `amplituhedron features` prints the current state:

| Kind | Implemented | Command |
|---|---|---|
| Core | 4 of 4 | `amplituhedron features --kind core` |
| Research | 55 of 55 | `amplituhedron features --kind research` |
| Assistant | 66 of 66 | `amplituhedron features --kind ai` |
| **All** | **125 of 125** | `amplituhedron features` |

The catalogue itself is the file [`features.json`](src/amplituhedron/data/features.json). The documentation build writes a catalogue page from it, with the modules that implement each feature.

<details>
<summary><b>The full list of features</b></summary>
<br>

| ID | Feature | Category |
|---|---|---|
| `C1` | Positive Grassmannian explorer | Core |
| `C2` | Interactive geometry explorer | Core |
| `C3` | Canonical form engine | Core |
| `C4` | Numerical verification laboratory | Core |
| `R01` | Exact Grassmannian arithmetic | A · Grassmannian computation |
| `R02` | Plücker coordinate engine | A · Grassmannian computation |
| `R03` | Grassmannian coordinate transformations | A · Grassmannian computation |
| `R04` | Positive matrix parameterisation library | A · Grassmannian computation |
| `R05` | Grassmannian dimension analyser | A · Grassmannian computation |
| `R06` | Positivity boundary detector | A · Grassmannian computation |
| `R07` | Positivity stability analyser | A · Grassmannian computation |
| `R08` | Grassmannian sampling engine | A · Grassmannian computation |
| `R09` | Positroid cell enumerator | B · Positroids and combinatorics |
| `R10` | Decorated permutation engine | B · Positroids and combinatorics |
| `R11` | Grassmann necklace generator | B · Positroids and combinatorics |
| `R12` | Positroid graph visualiser | B · Positroids and combinatorics |
| `R13` | Cell dimension calculator | B · Positroids and combinatorics |
| `R14` | Cell boundary relationship graph | B · Positroids and combinatorics |
| `R15` | Combinatorial equivalence detector | B · Positroids and combinatorics |
| `R16` | Plabic graph laboratory | B · Positroids and combinatorics |
| `R17` | High-dimensional projection engine | C · Amplituhedron geometry |
| `R18` | Geometric dimension analyser | C · Amplituhedron geometry |
| `R19` | Boundary stratification explorer | C · Amplituhedron geometry |
| `R20` | Geometric configuration comparison | C · Amplituhedron geometry |
| `R21` | External data sensitivity analyser | C · Amplituhedron geometry |
| `R22` | Degeneration and limit explorer | C · Amplituhedron geometry |
| `R23` | Convexity and positivity diagnostics | C · Amplituhedron geometry |
| `R24` | Geometric invariant calculator | C · Amplituhedron geometry |
| `R25` | Symbolic differential form algebra | D · Canonical forms and amplitudes |
| `R26` | Residue computation engine | D · Canonical forms and amplitudes |
| `R27` | Canonical form boundary validator | D · Canonical forms and amplitudes |
| `R28` | Scattering amplitude benchmark library | D · Canonical forms and amplitudes |
| `R29` | Momentum twistor utilities | D · Canonical forms and amplitudes |
| `R30` | Kinematic configuration validator | D · Canonical forms and amplitudes |
| `R31` | Symbolic amplitude simplifier | D · Canonical forms and amplitudes |
| `R32` | Amplitude identity verification | D · Canonical forms and amplitudes |
| `R33` | Arbitrary-precision computation engine | E · Numerical research |
| `R34` | Numerical conditioning analyser | E · Numerical research |
| `R35` | Error propagation framework | E · Numerical research |
| `R36` | Adaptive precision controller | E · Numerical research |
| `R37` | Independent algorithm cross-validation | E · Numerical research |
| `R38` | Reproducible random experiment engine | E · Numerical research |
| `R39` | Large-scale parameter sweep engine | E · Numerical research |
| `R40` | Parallel computation framework | E · Numerical research |
| `R41` | Computational complexity profiler | E · Numerical research |
| `R42` | Numerical degeneracy detector | E · Numerical research |
| `R43` | Mathematical conjecture notebook | F · Research discovery and software |
| `R44` | Automated mathematical property testing | F · Research discovery and software |
| `R45` | Symbolic-to-numerical verification bridge | F · Research discovery and software |
| `R46` | Mathematical reference database | F · Research discovery and software |
| `R47` | Research experiment registry | F · Research discovery and software |
| `R48` | Automated research report generator | F · Research discovery and software |
| `R49` | Literature and citation manager | F · Research discovery and software |
| `R50` | Research reproducibility manager | F · Research discovery and software |
| `R51` | Algorithm comparison dashboard | F · Research discovery and software |
| `R52` | Interactive mathematical documentation | F · Research discovery and software |
| `R53` | Plugin architecture | F · Research discovery and software |
| `R54` | Benchmark and regression suite | F · Research discovery and software |
| `R55` | Research collaboration and export system | F · Research discovery and software |
| `AI01` | Unified chat client for Anthropic, OpenAI, xAI and OpenAI-compatible endpoints | A · Provider layer |
| `AI02` | Provider auto-detection and explicit selection | A · Provider layer |
| `AI03` | Model discovery and automatic default-model resolution | A · Provider layer |
| `AI04` | Deterministic offline mock with record/replay cassettes | A · Provider layer |
| `AI05` | Streaming responses with incremental callbacks | A · Provider layer |
| `AI06` | Retry, back-off, rate-limit and timeout handling | A · Provider layer |
| `AI07` | Token and cost accounting with hard budgets | A · Provider layer |
| `AI08` | Content-addressed response cache | A · Provider layer |
| `AI09` | Provider fallback chain | A · Provider layer |
| `AI10` | Secret hygiene: key redaction and .env loading | A · Provider layer |
| `AI11` | Tool registry exporting lab functions as JSON-schema tools | B · Tools and grounded reasoning |
| `AI12` | Multi-step tool-calling agent loop | B · Tools and grounded reasoning |
| `AI13` | Structured-output validation with automatic repair | B · Tools and grounded reasoning |
| `AI14` | Versioned, hashed prompt template registry | B · Tools and grounded reasoning |
| `AI15` | Verification-first guardrail for numerical and mathematical claims | B · Tools and grounded reasoning |
| `AI16` | Epistemic status labels on every AI output | B · Tools and grounded reasoning |
| `AI17` | AI transcript logging into the experiment registry | B · Tools and grounded reasoning |
| `AI18` | Compact context builder for mathematical objects | B · Tools and grounded reasoning |
| `AI19` | Retrieval over references, theorems and documentation | B · Tools and grounded reasoning |
| `AI20` | Citation-grounded answering with unknown-citation rejection | B · Tools and grounded reasoning |
| `AI21` | Natural-language to verified computation (ask the lab) | C · Research copilots |
| `AI22` | Mathematical object explainer | C · Research copilots |
| `AI23` | Canonical form and singularity explainer | C · Research copilots |
| `AI24` | Derivation narrator from computation provenance | C · Research copilots |
| `AI25` | Notation and convention translator | C · Research copilots |
| `AI26` | LaTeX writer with structural lint | C · Research copilots |
| `AI27` | Conjecture generator with attached falsification tests | C · Research copilots |
| `AI28` | Counterexample hunter | C · Research copilots |
| `AI29` | Proof-sketch critic | C · Research copilots |
| `AI30` | Literature question answering | C · Research copilots |
| `AI31` | Related-work recommender | C · Research copilots |
| `AI32` | Experiment planner (what to compute next) | C · Research copilots |
| `AI33` | Parameter sweep designer with compute limits | C · Research copilots |
| `AI34` | Experiment result summariser | C · Research copilots |
| `AI35` | Numerical anomaly explainer | C · Research copilots |
| `AI36` | Identity checker from natural language or LaTeX | C · Research copilots |
| `AI37` | Research report narrator | D · Writing, documentation and teaching |
| `AI38` | Abstract and title generator | D · Writing, documentation and teaching |
| `AI39` | Figure caption writer | D · Writing, documentation and teaching |
| `AI40` | Alt-text generator | D · Writing, documentation and teaching |
| `AI41` | Glossary tutor at selectable level | D · Writing, documentation and teaching |
| `AI42` | Quiz generator with computed answer keys | D · Writing, documentation and teaching |
| `AI43` | Socratic tutor mode | D · Writing, documentation and teaching |
| `AI44` | API usage helper | D · Writing, documentation and teaching |
| `AI45` | Error diagnostician | D · Writing, documentation and teaching |
| `AI46` | Notebook assistant magics | D · Writing, documentation and teaching |
| `AI47` | Plugin scaffolder | E · Code and extension |
| `AI48` | Property-test suggester | E · Code and extension |
| `AI49` | Code-to-mathematics explainer | E · Code and extension |
| `AI50` | Restricted sandbox for generated snippets | E · Code and extension |
| `AI51` | Benchmark regression triage | E · Code and extension |
| `AI52` | Computer-algebra translation assistant | E · Code and extension |
| `AI53` | Integer-sequence and closed-form guesser | F · Machine-learning research tools |
| `AI54` | Symbolic expression clustering | F · Machine-learning research tools |
| `AI55` | Amplituhedron membership surrogate classifier | F · Machine-learning research tools |
| `AI56` | Boundary proximity regressor | F · Machine-learning research tools |
| `AI57` | Sweep anomaly detection | F · Machine-learning research tools |
| `AI58` | Dimensionality reduction with projection disclosure | F · Machine-learning research tools |
| `AI59` | Active boundary seeker | F · Machine-learning research tools |
| `AI60` | Sparse relation discovery between invariants | F · Machine-learning research tools |
| `AI61` | Model Context Protocol server | G · AI-native interfaces |
| `AI62` | llms.txt and machine-readable capability manifest | G · AI-native interfaces |
| `AI63` | Dashboard chat panel | G · AI-native interfaces |
| `AI64` | AI command-line interface | G · AI-native interfaces |
| `AI65` | AI REST endpoints | G · AI-native interfaces |
| `AI66` | Planner-executor-verifier-reporter research workflow | G · AI-native interfaces |

</details>

<p align="center"><img src="docs/_static/figures/divider.png" alt="" width="100%"></p>

## Notebooks

Twenty-two notebooks lead from the definitions to research tools. Each one explains the mathematics, calls the public API, asserts its key results, and ends with observations that keep theorems, exact computations and numerical evidence apart.

| # | Notebook | What you do in it |
|---|---|---|
| 01 | [Mathematical foundations](notebooks/01_mathematical_foundations.ipynb) | The definitions everything rests on, each computed exactly on a small example. |
| 02 | [Grassmannian matrix construction](notebooks/02_grassmannian_construction.ipynb) | Four ways to build totally positive and totally non-negative matrices. |
| 03 | [Positivity and minor verification](notebooks/03_positivity_verification.ipynb) | Exact positivity tests, Plücker relations and the reduced test on a cluster of minors. |
| 04 | [Positive external data](notebooks/04_external_data.ipynb) | External data on the moment curve, validated exactly, and its symmetries. |
| 05 | [The amplituhedron map](notebooks/05_amplituhedron_mapping.ipynb) | The map Y = C Z: its dimensions, its fibres and its brackets. |
| 06 | [Geometric boundary exploration](notebooks/06_boundary_exploration.ipynb) | Faces of cyclic polytopes by Gale's condition, and facets for k ≥ 2. |
| 07 | [Triangulations and cell decompositions](notebooks/07_triangulation_cells.ipynb) | Positroid cells, their f-vector and the closure poset. |
| 08 | [Canonical forms](notebooks/08_canonical_forms.ipynb) | Forms and residues, and exact canonical functions of simplices and polygons. |
| 09 | [Scattering amplitudes](notebooks/09_scattering_amplitudes.ipynb) | Spinors, momentum twistors and Parke–Taylor against Berends–Giele recursion. |
| 10 | [Numerical validation and experiments](notebooks/10_numerical_validation.ipynb) | Floating-point error measured against exact answers, with adaptive precision. |
| 11 | [Interactive visualisation](notebooks/11_visualization.ipynb) | Every family of plots, and what each projection does not show. |
| 12 | [Research results and analysis](notebooks/12_research_analysis.ipynb) | A queryable record of experiments, sweeps as tables, and reports. |

<details>
<summary><b>Notebooks 13 to 22: advanced topics</b></summary>
<br>

| # | Notebook | What you do in it |
|---|---|---|
| 13 | [Advanced positive geometry and boundary stratification](notebooks/13_advanced_positive_geometry.ipynb) | Boundaries of cells by two independent rules, and Eulerian posets. |
| 14 | [Triangulations and canonical form reconstruction](notebooks/14_triangulation_form_reconstruction.ipynb) | One canonical function from different triangulations, and the six-term identity. |
| 15 | [Momentum twistors and scattering kinematics](notebooks/15_momentum_twistors_kinematics.ipynb) | Exact conversion between spinors and momentum twistors, and planar invariants. |
| 16 | [Symbolic integration and differential equations](notebooks/16_symbolic_integration_differential_equations.ipynb) | Polylogarithm identities, symbols and the five-term relation. |
| 17 | [Cluster algebras and amplituhedron connections](notebooks/17_cluster_algebras.ipynb) | Mutations, the Laurent phenomenon and the associahedron of Gr(2, n). |
| 18 | [Singularities, factorisation and Landau analysis](notebooks/18_singularities_factorization_landau.ipynb) | Soft and collinear limits, factorisation on poles and Landau singularities. |
| 19 | [Algebraic and numerical methods](notebooks/19_algebraic_numerical_geometry.ipynb) | The Plücker ideal, Gröbner bases and elimination. |
| 20 | [High-performance computational geometry](notebooks/20_high_performance_computational_geometry.ipynb) | Batched minors, parallel maps with deterministic seeds, and what floats lose. |
| 21 | [Research data mining and pattern discovery](notebooks/21_research_pattern_discovery.ipynb) | Reference datasets, reproducible sampling and the search for patterns. |
| 22 | [Independent verification and benchmarking](notebooks/22_independent_verification_benchmarking.ipynb) | Independent algorithms, benchmarks, property tests and stored baselines. |

</details>

```bash
jupyter lab notebooks/
```

<p align="center"><img src="docs/_static/figures/divider.png" alt="" width="100%"></p>

## Assistant

The assistant is optional. It lets you ask a question in plain words, and it answers by calling the laboratory's own tools, which compute exact values.

<p align="center"><img src="docs/_static/figures/guardrail_flow.png" alt="A row of five boxes joined by arrows above a table of three example answers with their labels" width="88%"></p>

**What it does.** It answers questions with tool calls, explains cells, forms and code, drafts LaTeX and reports, proposes experiments and conjectures to test, and serves the tools to other programs over the Model Context Protocol.

**What it never does.** It never presents a number as verified unless a tool returned that number in the same exchange. It never raises the label of an answer, only lowers it. It never prints an API key: commands report the name of the key variable and whether it is set.

| Provider | Set this variable | Notes |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | Chat Completions, with a fallback to the Responses API |
| Anthropic | `ANTHROPIC_API_KEY` | Messages API |
| xAI | `XAI_API_KEY` | base URL `https://api.x.ai/v1` |
| Compatible servers | `AMPLITUHEDRON_AI_BASE_URL` | any OpenAI-compatible server; `AMPLITUHEDRON_AI_API_KEY` is optional |
| Offline mock | nothing | used when no key is set, so tests and notebooks run without a network |

The model is discovered from the provider's list, or set with `AMPLITUHEDRON_AI_MODEL`.

Every answer carries one of four labels:

| Label | Meaning |
|---|---|
| `verified-by-computation` | every number in the text was returned by a laboratory tool in the same exchange |
| `cited` | backed by entries of the reference and statement catalogues, not by a computation |
| `unverified` | model output that was not checked |
| `speculative` | a suggestion to test, not a result |

```bash
export OPENAI_API_KEY="paste-your-key-here"
amplituhedron ai ask "How many positroid cells does the non-negative Grassmannian Gr(2,5) have?"
amplituhedron verify --live
```

A verified answer begins with its label and lists its evidence:

```text
> Status: VERIFIED by computation - every number below was returned by a laboratory tool

The non-negative Grassmannian Gr(2,5) has 131 positroid cells.

**Evidence**
- `count_cells(k=2, n=5)` returned `131` (status: exact)
```

**MCP server.** `amplituhedron ai mcp` serves the same tools over the Model Context Protocol on standard input and output, so an MCP client can call them directly. The file [`llms.txt`](llms.txt) indexes the documentation for language models.

Read more in the [assistant documentation](docs/05-ai/01_overview.md).

<p align="center"><img src="docs/_static/figures/divider.png" alt="" width="100%"></p>

## Interfaces

One library, several ways in. All of them return the same values with the same status labels.

**Python**

```python
from amplituhedron import Lab

lab = Lab()  # n = 6, k = 2, m = 4 unless you pass other parameters
print(lab.positivity(lab.positive_matrix()).classification)  # totally-positive
```

<details>
<summary><b>Command line</b></summary>
<br>

```bash
amplituhedron cells count --k 2 --n 5                                    # 131
amplituhedron grassmannian classify --matrix "1,0,-1,-2;0,1,3,4"         # totally-positive
amplituhedron forms polygon --points "0,0;2,0;2,2;0,2" --at "0.5,0.7"    # 1600/273
```

See the [command-line guide](docs/06-sdk/02_cli.md).

</details>

<details>
<summary><b>REST</b></summary>
<br>

```bash
pip install -e ".[server]"
python -m amplituhedron.server.app &        # listens on 127.0.0.1:8000
curl "http://127.0.0.1:8000/v1/cells/count?k=2&n=5"
```

```json
{"ok": true, "result": {"k": 2, "n": 5, "count": 131}, "status": "exact", "references": ["Postnikov2006"]}
```

See the [REST guide](docs/06-sdk/03_rest_api.md) and the [OpenAPI document](sdk/openapi.json).

</details>

<details>
<summary><b>JavaScript and TypeScript</b></summary>
<br>

```javascript
import { AmplituhedronClient } from "./sdk/js/amplituhedron.js";

const client = new AmplituhedronClient({ baseUrl: "http://127.0.0.1:8000" });
console.log((await client.countCells(2, 5)).result.count); // 131
```

See the [JavaScript guide](docs/06-sdk/04_javascript_sdk.md) and the [client](sdk/js).

</details>

Plugins and export to LaTeX, Mathematica, Macaulay2 and Sage are described in the [plugin guide](docs/06-sdk/05_plugins.md) and the [interoperability guide](docs/06-sdk/06_interoperability.md).

## Verify your installation

```bash
bash scripts/verify.sh          # everything the workflow runs, then the self-test; ends with ALL CHECKS PASSED
amplituhedron verify --live     # also checks the assistant against your provider; needs an API key
```

The [verify and publish guide](docs/01-start/03_verify_and_publish.md) walks through both on Ubuntu, and says what to do when a step fails.

<p align="center"><img src="docs/_static/figures/divider.png" alt="" width="100%"></p>

## Scientific integrity

<p align="center"><img src="docs/_static/figures/status_legend.png" alt="A table of seven rows: a meter of six pips, the name of a status label, its meaning and an example" width="88%"></p>

Every result carries a status label, and a combined result inherits the weakest label of its inputs.

| Label | Meaning |
|---|---|
| `theorem` | A published theorem applies; the reference is attached to the result. |
| `exact` | Computed in exact arithmetic; no approximation was made. |
| `certified` | Numerical, with a rigorous enclosure (interval arithmetic) that proves the stated property. |
| `numeric` | Floating-point or multi-precision evaluation with a stated tolerance. |
| `experimental` | An algorithm whose mathematical scope is still being established; treat its output as exploratory. |
| `conjectural` | A statement supported by evidence but not proved; evidence is not proof. |

Text from the assistant that nothing has confirmed carries a seventh label, `ai-unverified`, the weakest of all.

**Projections.** Plots of objects that live in more than three dimensions are projections, and each such plot says so: *this picture shows a shadow of a higher-dimensional object, not the object itself.* A projection does not contain all information about the object.

**Limitations.** The sufficiency of the sign-flip conditions for m = 4 is a conjecture, and the library labels it as one. A general canonical form for m = 4 with k ≥ 2, the loop amplituhedron beyond the one-loop MHV integrand, and the construction of BCFW cells for k ≥ 2 are documented next steps, not results. A few parts are labelled `experimental` where they are defined: push-forwards of forms, boundary strata for k ≥ 2, measured factorisation on poles, and the two-loop positivity test. The [limitations and roadmap](docs/08-research/03_limitations_and_roadmap.md) page lists what is exact, what is numerical and what is open, and the [status of statements](docs/02-mathematics/08_status_of_statements.md) page lists every theorem and conjecture the library relies on.

## Reproducibility

<p align="center"><img src="docs/_static/figures/registry_timeline.png" alt="Eleven labelled rows, each with one short horizontal bar placed along a time axis, in three colours" width="88%"></p>

Sampling draws from a seed that is part of the configuration. Each experiment records its configuration, its outputs and its environment in a registry, and `amplituhedron experiment reproduce <run-id>` runs it again and compares. A research bundle packs records, notebooks and figures into one archive whose members are checked by SHA-256 digests. Details are in the [reproducibility guide](docs/07-architecture/04_reproducibility.md).

## Citing

If you use the laboratory in your research, please cite it. The file [`CITATION.cff`](CITATION.cff) holds the metadata, and this is the BibTeX entry:

```bibtex
@software{amplituhedron,
  title   = {Amplituhedron: a computational laboratory for positive geometry and scattering amplitudes},
  author  = {{The Amplituhedron Authors}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/OWNER/Amplituhedron}
}
```

The sources the library itself relies on are listed in the [references](docs/08-research/04_references.md).

## Contributing

Contributions of mathematics, code, documentation and notebooks are welcome. [`CONTRIBUTING.md`](CONTRIBUTING.md) explains the layout and the checks, and `python scripts/check.py all` runs what continuous integration runs. Please read the [code of conduct](CODE_OF_CONDUCT.md), and report security problems as described in [`SECURITY.md`](SECURITY.md).

## Licence

Released under the [MIT licence](LICENSE).

<p align="center"><img src="docs/_static/figures/palette_strip.png" alt="Three rows of labelled colour swatches with their hexadecimal codes" width="70%"></p>
