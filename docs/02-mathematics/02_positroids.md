# Positroid cells

The totally nonnegative Grassmannian splits into finitely many *positroid cells*. Each cell is the set of points whose matroid, the pattern of vanishing and nonvanishing Plücker coordinates, is a fixed positroid. Cells are labelled combinatorially in several equivalent ways, and the cell structure is the bridge between the positive Grassmannian and the plabic graphs of the next page.

## Affine permutations

A *bounded affine permutation* is a bijection $f:\mathbb{Z}\to\mathbb{Z}$ with $f(i+n)=f(i)+n$, $i \le f(i) \le i+n$, and $\sum_{i=1}^n (f(i)-i) = kn$. Loops have $f(i)=i$ and coloops $f(i)=i+n$. The affine permutation of a cell records where each label is sent, and the dimension of the cell is $k(n-k)$ minus the number of inversions of $f$ [KnutsonLamSpeyer2013].

For the top cell of $\mathrm{Gr}(2,4)$, the map is the shift $f(i)=i+k$. Every maximal minor is positive, so the cell has no inversions and dimension $4$.

```python
>>> from amplituhedron.positroids.from_matrix import affine_from_matrix
>>> from amplituhedron.positroids.cell_dimension import dimension_by_length
>>> f = affine_from_matrix([[1, 0, -1, -2], [0, 1, 2, 3]])
>>> f
AffinePermutation(values=(3, 4, 5, 6))
>>> dimension_by_length(f)
4

```

## Grassmann necklaces and Oh's theorem

A *Grassmann necklace* is a sequence $\mathcal{I}_1,\dots,\mathcal{I}_n$ of $k$-subsets, each the lexicographically minimal basis of the matroid with respect to a cyclically shifted order. Going from $\mathcal{I}_i$ to $\mathcal{I}_{i+1}$ removes $i$ and adds one element. The necklace of a cell determines the cell, and the library computes it directly:

```python
>>> from amplituhedron.positroids.necklace import necklace_from_affine
>>> necklace_from_affine(f)
((1, 2), (2, 3), (3, 4), (1, 4))

```

Oh's theorem states that a positroid is an intersection of cyclically shifted Schubert matroids [Oh2011]. This is what makes positroid varieties cut out by Plücker coordinate vanishing and cyclic rank conditions, and it is the reason that the matroid of a point determines its cell.

## Le-diagrams

Postnikov's Le-diagrams are fillings of a Young diagram $\lambda$ inside a $k \times (n-k)$ box with boxes marked $0$ or $1$, such that no box marked $0$ has a $1$ both to its left in its row and above it in its column. Postnikov shows that Le-diagrams in the box are in bijection with positroid cells, and that the number of ones is the dimension [Postnikov2006]. For $\mathrm{Gr}(2,4)$ there are $33$ of them:

```python
>>> from amplituhedron.positroids.le_diagram import enumerate_le_diagrams
>>> len(enumerate_le_diagrams(2, 4))
33

```

## Counts

The cells of $\mathrm{Gr}(k,n)$ are counted by dimension in the $f$-vector $(f_0,f_1,\dots,f_{k(n-k)})$. The library enumerates the cells and checks the Euler characteristic, which is $1$ for the positive Grassmannian:

```python
>>> from amplituhedron.positroids.enumeration import count_cells, f_vector
>>> f_vector(2, 4)
[6, 12, 10, 4, 1]
>>> count_cells(2, 5)
131

```

Williams's enumeration of totally positive Grassmann cells is the classical reference for these counts [Williams2005]. The values quoted here are the ones the library enumerates, and each is exact.

## The closure poset

Ordering cells by inclusion of closures gives the closure poset. The library builds it as a directed graph with an edge from each cell to each of its codimension-one boundaries, and it tests whether the poset is Eulerian, meaning that its Möbius function has the sign $(-1)^{\text{dimension difference}}$ on all comparable pairs.

```python
>>> from amplituhedron.positroids.poset import closure_poset, is_eulerian
>>> P = closure_poset(2, 4)
>>> len(P.nodes)
33
>>> is_eulerian(P)
True

```

## Figures

![Bar chart of the number of positroid cells of each dimension for three Grassmannians](../_static/figures/cell_counts.png)

The $f$-vectors of $\mathrm{Gr}(2,4)$, $\mathrm{Gr}(2,5)$ and $\mathrm{Gr}(3,6)$, one bar per dimension.

![The closure poset of Gr(2,4), with its 33 cells in rows by dimension](../_static/figures/hasse_gr24.png)

The 33 cells of $\mathrm{Gr}(2,4)$ in rows by dimension, with a line for each codimension-one boundary.

![All 33 Le-diagrams that fit in a 2 by 2 box](../_static/figures/le_diagrams.png)

The Le-diagrams in a $2 \times 2$ box, one for each cell, with ones counting the dimension.

![Chord diagrams of four positroid cells of Gr(2,5)](../_static/figures/chord_diagrams.png)

Four cells of $\mathrm{Gr}(2,5)$ drawn as chord diagrams of their affine permutations, with an arrow from $i$ to $f(i)$; this projection of the combinatorial data does not show the geometry of the cells.

## Status

:::{note}
**Status.** Oh's theorem [Oh2011], the dimension formula [KnutsonLamSpeyer2013] and the bijection between Le-diagrams and cells [Postnikov2006] are theorems. The counts, the $f$-vectors and the Eulerian check are exact computations for the cases shown; the Eulerian property for all $k$ and $n$ is not claimed here. The API pages are {doc}`from_matrix <../api/generated/amplituhedron.positroids.from_matrix>`, {doc}`enumeration <../api/generated/amplituhedron.positroids.enumeration>`, {doc}`necklace <../api/generated/amplituhedron.positroids.necklace>` and {doc}`poset <../api/generated/amplituhedron.positroids.poset>`. The related notebook is `notebooks/02_grassmannian_construction.ipynb`.
:::
