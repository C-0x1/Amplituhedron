# Canonical forms

A positive geometry is a region with a distinguished differential form, its canonical form, whose residues on the boundaries are the canonical forms of the boundaries [ArkaniHamedBaiLam2017]. Amplituhedra are positive geometries, and their canonical forms are the integrands that the amplitude literature studies. This page describes how the library computes them for the cases it treats, and which checks it runs.

## Positive geometries and residues

For a polytope in $\mathbb{R}^d$ with a dlog form on its boundary, the canonical form is the unique top form $\Omega$ with simple poles only on the boundary, with residue $\pm 1$ on each facet, and with the residue recursion holding on every boundary [ArkaniHamedBaiLam2017, Lam2022]. For a simplex the canonical form is the standard dlog form, and for a general polytope it is the sum of the forms of the simplices of any triangulation. The library follows this route: the function `canonical_function` sums the simplex functions of a fan triangulation.

## Triangulations and independence

A triangulation of a polygon from one vertex is a *fan*, and the library builds the fan from any reference label. The sum of the simplex forms is independent of the triangulation, and the sum is the canonical function. Individual terms have spurious poles on the chords of the fan, which cancel in the sum. The library checks both facts:

```python
>>> from fractions import Fraction
>>> from amplituhedron.tree.external_data import moment_curve_data
>>> from amplituhedron.tree.mapping import amplituhedron_map
>>> from amplituhedron.forms.polytope import canonical_function, spurious_poles, independence_check
>>> Z = moment_curve_data([1, 2, 3, 4, 5, 6], 3)
>>> Y = amplituhedron_map([[1, 1, 1, 1, 1, 1]], Z)
>>> canonical_function(Y, Z)
Fraction(19, 4400)
>>> spurious_poles(Z)
[(1, 3), (1, 4), (1, 5)]
>>> independence_check(Y, Z).value['independent']
True

```

The three spurious poles are the diagonals of the fan from vertex $1$. The check computes the sum from several fans and compares the exact values.

## Adjoints

For a polygon the numerator of the canonical function is a polynomial, the *adjoint*, and the denominator is the product of the brackets $\langle Y\,i\,i{+}1\rangle$ around the boundary. For this example the ratio of the two reproduces the canonical function exactly:

```python
>>> from amplituhedron.forms.adjoint import adjoint_value, denominator_value
>>> adjoint_value(Y, Z) / denominator_value(Y, Z)
Fraction(19, 4400)

```

The adjoint of a tree amplituhedron is studied in [RanestadSinnTelen2024]. The library evaluates the adjoint at points and reports where it vanishes on the residual points of the boundary, and it does not claim the general identity for all $k$, $m$ and $n$.

## The case m = 2

The $m=2$ tree amplituhedron is triangulated by the kermit cells, which are indexed by pairs of labels and give a triangulation of the amplituhedron [ArkaniHamedThomasTrnka2018, ParisiShermanBennettWilliams2023]. The canonical form is the sum of the kermit forms, and the library computes it in exact arithmetic for the sizes it supports.

## The case n = k + m

When $n=k+m$ the external data is square and the amplituhedron is the positive Grassmannian itself, so its top form is the dlog form of the Grassmannian measure, with poles on the consecutive minors [ArkaniHamedBaiLam2017]. The library checks this form symbolically for small $k$ and $n$.

## Figures

![A heat map of the canonical function of a pentagon on a logarithmic colour scale](../_static/figures/form_heatmap.png)

The canonical function of a convex pentagon on a logarithmic colour scale, positive inside and growing towards each edge.

![Three fan terms with poles on the chords, summing to a finite function](../_static/figures/spurious_poles.png)

The three terms of the fan triangulation of a pentagon, each with a pole on a chord, whose poles cancel in the sum.

![The canonical form of a triangle with a residue on each edge](../_static/figures/residues.png)

The canonical form of a triangle has a simple pole on each edge, and its residue on an edge is the form of that edge.

![The adjoint curve of a pentagon, a conic outside the pentagon](../_static/figures/adjoint_curve.png)

The numerator of the canonical function of a pentagon is a conic through the five points where the lines of non-adjacent edges meet, and the conic stays outside the pentagon.

## Status

:::{note}
**Status.** The canonical form of a positive geometry, its residue property and the simplex and triangulation formulas are theorems [ArkaniHamedBaiLam2017]. The independence of the fan sum is an exact computation for the cases shown. The adjoint identity for general $k$, $m$, $n$ is not claimed here, and the adjoint results are labelled as the work of [RanestadSinnTelen2024]. The API pages are {doc}`polytope <../api/generated/amplituhedron.forms.polytope>`, {doc}`adjoint <../api/generated/amplituhedron.forms.adjoint>`, {doc}`triangulations <../api/generated/amplituhedron.forms.triangulations>` and {doc}`residues <../api/generated/amplituhedron.forms.residues>`. The related notebook is `notebooks/08_canonical_forms.ipynb`.
:::
