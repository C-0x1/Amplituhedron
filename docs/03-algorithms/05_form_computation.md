# Computing canonical functions

The canonical function of an amplituhedron is a rational function of the external data and of the point $Y$. Computing it means choosing a triangulation, summing the simplex or cell functions, and checking that the sum does not depend on the choice. This page describes those steps for the cases the library supports, and the checks it runs after each step.

## Triangulations

For a convex polygon, a triangulation is a set of triangles whose union is the polygon and whose interiors are disjoint. The simplest is the fan from one vertex. The library builds the fan from any reference label, and it can also build a triangulation from the convex hull of the data:

```python
>>> from fractions import Fraction
>>> from amplituhedron.forms.triangulations import fan, triangulation_from_hull
>>> from amplituhedron.tree.external_data import moment_curve_data
>>> fan(6, 2)
[(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6)]
>>> Z = moment_curve_data([1, 2, 3, 4, 5, 6], 3)
>>> triangulation_from_hull(Z)
[(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6)]

```

A triangulation is valid when the simplices cover the polygon exactly once, and `is_triangulation_of_cyclic` checks this combinatorially for the cyclic polytopes of the library.

## Spurious poles

Each simplex term in the sum has poles on the lines through the diagonals that its triangle uses. These poles are *spurious*: they do not belong to the canonical form, and they cancel when the terms are added. For the fan from vertex $1$ the spurious poles are the diagonals $(1,3)$, $(1,4)$ and $(1,5)$:

```python
>>> from amplituhedron.forms.polytope import spurious_poles
>>> spurious_poles(Z)
[(1, 3), (1, 4), (1, 5)]

```

The library lists the poles before summing, so that a user can see which ones must cancel.

## Independence

The canonical function does not depend on the triangulation. The check `independence_check` computes the sum from several fans and compares the exact values, and `triangulation_independent` returns the answer of that comparison:

```python
>>> from amplituhedron.tree.mapping import amplituhedron_map
>>> from amplituhedron.forms.validation import triangulation_independent
>>> Y = amplituhedron_map([[1, 1, 1, 1, 1, 1]], Z)
>>> triangulation_independent(Y, Z)
True

```

## The kermit formula for m = 2

For $m=2$ the library uses the kermit triangulation, whose cells are indexed by pairs $(i,j)$ with $2 \le i < j \le n-1$ [ArkaniHamedThomasTrnka2018, ParisiShermanBennettWilliams2023]. The canonical function is the sum of one term per cell, and the function `omega_m2` evaluates it exactly. A point on a pole of a cell raises an error rather than returning a wrong value:

```python
>>> from amplituhedron.tree.m2_cells import kermit_cells
>>> from amplituhedron.forms.amplituhedron_m2 import omega_m2
>>> kermit_cells(6, 2)
[(2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5)]
>>> C = [[Fraction(1), Fraction(0), Fraction(-18, 41), Fraction(-6, 19), Fraction(-6, 25), Fraction(-6, 37)],
...      [Fraction(0), Fraction(1), Fraction(2, 3), Fraction(18, 43), Fraction(18, 61), Fraction(18, 97)]]
>>> from amplituhedron.tree.external_data import moment_curve_data
>>> Z4 = moment_curve_data([1, 2, 3, 4, 5, 6], 4)
>>> Y4 = amplituhedron_map(C, Z4)
>>> round(float(omega_m2(Y4, Z4).value), 8)
0.00147503

```

The value is positive, as it must be inside the amplituhedron, and the membership test of the previous page confirms that the point is inside.

## Positivity

A canonical function of an amplituhedron is positive inside and has simple poles on the boundary. The library checks positivity on sampled points, and the figure below shows one line through a pentagon. Positivity on samples is not a proof, and the library labels the check accordingly.

## Figures

![The canonical function of a pentagon along a horizontal line, positive between the two edges it crosses](../_static/figures/positivity_profile.png)

The canonical function of a pentagon along a line through its interior, positive between the two edges that the line crosses.

![The canonical function of a pentagon at one point, computed from two fan triangulations](../_static/figures/independence.png)

The same point evaluated through two different fan triangulations, where the terms differ but the two sums are the same exact rational number.

## Status

:::{note}
**Status.** The fan and hull triangulations are exact constructions. The independence of the canonical function from the triangulation is a theorem of the literature [ArkaniHamedBaiLam2017], and the library checks it exactly for the cases shown. The kermit formula for $m=2$ is a theorem [ArkaniHamedThomasTrnka2018], and `omega_m2` reports the status `theorem`. The positivity profile is a sampled check and is not a proof. The API pages are {doc}`triangulations <../api/generated/amplituhedron.forms.triangulations>`, {doc}`polytope <../api/generated/amplituhedron.forms.polytope>`, {doc}`validation <../api/generated/amplituhedron.forms.validation>` and {doc}`amplituhedron_m2 <../api/generated/amplituhedron.forms.amplituhedron_m2>`. The related notebook is `notebooks/14_triangulation_form_reconstruction.ipynb`.
:::
