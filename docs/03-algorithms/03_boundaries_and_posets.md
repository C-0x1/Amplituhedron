# Boundaries and posets

The boundary of a positroid cell is a union of lower-dimensional cells, and the boundary relation makes the cells into a poset. Computing the boundary of a cell is needed for the amplituhedron's own boundaries, for the Eulerian structure of the closure poset and for the canonical forms, whose residues live on boundaries. This page gives two algorithms for the codimension-one boundaries, which must agree, and the poset statistics that the library checks.

## Two rules for the boundary

A cell of codimension one in the closure of $S_f$ is obtained by setting one Plücker coordinate to zero. The library finds these boundary cells in two independent ways.

The first is the affine Bruhat rule. For positions $i<j<i+n$ with $f(i)<f(j)$, if no position $c$ strictly between $i$ and $j$ has $f(i)<f(c)<f(j)$, then exchanging the two values, periodically, gives a boundary cell [KnutsonLamSpeyer2013]. The rule only inspects the affine permutation.

The second is matroid containment. A cell $S_g$ lies in the closure of $S_f$ exactly when the bases of $g$ are bases of $f$, and the codimension-one boundaries are the cells of one dimension less whose bases are contained in those of $f$ [Oh2011]. The library checks this against the first rule for all cells of $\mathrm{Gr}(2,4)$:

```python
>>> from amplituhedron.positroids.affine import AffinePermutation
>>> from amplituhedron.positroids.boundaries import boundary_cells, boundaries_by_matroids
>>> from amplituhedron.positroids.enumeration import enumerate_cells
>>> f = AffinePermutation((3, 4, 5, 6))
>>> [g.values for g in boundary_cells(f)]
[(2, 4, 5, 7), (3, 4, 6, 5), (3, 5, 4, 6), (4, 3, 5, 6)]
>>> sorted(boundaries_by_matroids(f, enumerate_cells(2, 4))) == boundary_cells(f)
True

```

The top cell of $\mathrm{Gr}(2,4)$ has four boundary cells. Each of them vanishes on exactly one Plücker coordinate, and that coordinate is cyclically consecutive. The bases of each boundary cell are the six pairs minus that one:

```python
>>> from itertools import combinations
>>> from amplituhedron.positroids.oh import bases_of_cell
>>> pairs = set(combinations(range(1, 5), 2))
>>> [sorted(pairs - bases_of_cell(g)) for g in boundary_cells(f)]
[[(1, 2)], [(1, 4)], [(3, 4)], [(2, 3)]]

```

## The closure poset

The closure poset of $\mathrm{Gr}(k,n)$ is a graded poset whose rank function is the dimension. Its Möbius function on an interval $[S_g, S_f]$ is $(-1)^{\dim f - \dim g}$ when the poset is Eulerian, which is the property that the library tests. The test uses the Möbius function of all comparable pairs, so it is a global statement and not a sample check:

```python
>>> from amplituhedron.positroids.poset import closure_poset, is_eulerian
>>> is_eulerian(closure_poset(2, 4))
True
>>> is_eulerian(closure_poset(2, 5))
True

```

## Boundary matrices

A boundary matrix is a totally nonnegative matrix whose cell is a boundary of the cell in question. For the top cell of $\mathrm{Gr}(2,4)$, the matrix below is totally nonnegative with $p_{12}=0$ and all other maximal minors positive. Its cell is the boundary on which $p_{12}$ vanishes:

```python
>>> from amplituhedron.positroids.from_matrix import affine_from_matrix
>>> from amplituhedron.grassmannian.positivity import classify
>>> C = [[1, 1, 1, 1], [0, 0, 1, 2]]
>>> classify(C).value
'totally-nonnegative'
>>> affine_from_matrix(C) in boundary_cells(f)
True

```

The matrix is a point of the closure, and its cell is codimension one because exactly one minor vanishes. The library reads the cell of a matrix from its vanishing pattern, so the test is exact.

## Complexity

The Bruhat rule examines $O(n^2)$ pairs of positions and, for each pair, a window of at most $n$ values, so it costs $O(n^3)$ elementary comparisons. The matroid method enumerates the bases of every cell and is slower, but it is independent of the affine calculus. The library uses the first method by default.

## Figure

![The top cell of Gr(2,4) and its four boundaries, each drawn as a plabic graph](../_static/figures/boundary_poset_slice.png)

The top cell of $\mathrm{Gr}(2,4)$ with its four codimension-one boundaries, on each of which exactly one consecutive Plücker coordinate vanishes.

## Status

:::{note}
**Status.** The boundary structure of positroid cells, the matroid description of closure and the Eulerian property of the closure poset are theorems in the literature [KnutsonLamSpeyer2013, Oh2011, Williams2005]. The doctests on this page are exact computations for $\mathrm{Gr}(2,4)$ and $\mathrm{Gr}(2,5)$; the Eulerian property for all $k$ and $n$ is not established here by the library. The complexity statement describes the implemented method. The API pages are {doc}`boundaries <../api/generated/amplituhedron.positroids.boundaries>` and {doc}`poset <../api/generated/amplituhedron.positroids.poset>`. The related notebook is `notebooks/06_boundary_exploration.ipynb`.
:::
