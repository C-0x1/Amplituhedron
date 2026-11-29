# Computing canonical forms

This tutorial computes the canonical function of a polygon, the facets of a cyclic polytope and the canonical function of the $m=2$ amplituhedron. Each value is an exact rational number, and each example below is the same computation that the form tests perform.

## The canonical function

A positive geometry $X$ has a canonical form $\Omega(X)$, a top-degree rational form whose poles lie on the boundary of $X$ and whose residues on boundaries are the canonical forms of those boundaries [ArkaniHamedBaiLam2017]. For a region of dimension $d$ with rational coordinates, the canonical function is the rational function that $\Omega(X)$ becomes in a chart.

## A polygon

For $k=1$ and $m=2$ the tree amplituhedron is a convex polygon with $n$ vertices. Take six points on the moment curve in $\mathbb{R}^3$, so that $Z$ is $6 \times 3$. Then $\mathcal{A}_{6,1,2}$ is a hexagon, and the image of the single row $C = (1,1,1,1,1,1)$ is a point $Y$ inside it:

```python
>>> from amplituhedron.tree.external_data import moment_curve_data
>>> from amplituhedron.tree.mapping import amplituhedron_map
>>> from amplituhedron.forms.polytope import canonical_function
>>> Z = moment_curve_data([1, 2, 3, 4, 5, 6], 3)
>>> Y = amplituhedron_map([[1, 1, 1, 1, 1, 1]], Z)
>>> canonical_function(Y, Z)
Fraction(19, 4400)

```

The canonical function of a polygon is the sum over a triangulation of the simplex forms, and the sum does not depend on the triangulation. The fan triangulation joins every vertex to the first one, and for a hexagon it has $6 - 2 = 4$ triangles:

```python
>>> from amplituhedron.forms.triangulations import fan
>>> fan(6, 2)
[(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6)]

```

## The adjoint of a polygon

For a polygon the numerator of the canonical function is a polynomial, the *adjoint*, and the denominator is the product of the brackets $\langle Y\,i\,i{+}1\rangle$ around the boundary of the polygon. For the hexagon above, the ratio of the two reproduces the canonical function exactly:

```python
>>> from amplituhedron.forms.adjoint import adjoint_value, denominator_value
>>> adjoint_value(Y, Z) / denominator_value(Y, Z)
Fraction(19, 4400)

```

The identity of the adjoint for general $k$, $m$ and $n$ is studied in [RanestadSinnTelen2024], and this page does not claim it. The example is one exact check.

## The cyclic polytope

For $k=1$ the amplituhedron is the cyclic polytope $C(n,m)$ [Gale1963]. Gale's evenness condition describes its facets, and the library counts them with the closed form, here for $n=6$ and $m=4$:

```python
>>> from amplituhedron.tree.cyclic_polytope import num_facets
>>> num_facets(6, 4)
9

```

The $f$-vector of the polygon $C(6,2)$ records its vertices and edges, and a hexagon has six of each:

```python
>>> from amplituhedron.tree.cyclic_polytope import f_vector
>>> f_vector(6, 2)
[6, 6]

```

## The m = 2 amplituhedron

For $m=2$ the canonical function is a sum over the kermit cells of the triangulation. The library lists those cells for $n=6$ and $k=2$, as pairs $(i,j)$ with $2 \le i < j \le n-1$:

```python
>>> from amplituhedron.tree.m2_cells import kermit_cells
>>> kermit_cells(6, 2)
[(2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5)]

```

Each pair names one cell of the triangulation, so the number of kermit cells is the number of such pairs, here six.

## Status

The canonical form of a positive geometry, its residue property and the simplex and triangulation formulas are theorems [ArkaniHamedBaiLam2017]. The polygon value, the facet count and the $f$-vector are exact computations. The adjoint identity for general $k$, $m$ and $n$ is not claimed here. The API pages for this tutorial are {doc}`polytope <../api/generated/amplituhedron.forms.polytope>`, {doc}`triangulations <../api/generated/amplituhedron.forms.triangulations>` and {doc}`cyclic polytope <../api/generated/amplituhedron.tree.cyclic_polytope>`. The related notebook is `notebooks/08_canonical_forms.ipynb`.
