# Exploring positroid cells

This tutorial enumerates the positroid cells of $\mathrm{Gr}_{\ge 0}(2,n)$, inspects one cell from a matrix, draws the trips of a plabic graph and walks the poset of cells by closure. The counts are exact and the same on every machine.

## Enumerating cells

The positroid cells of $\mathrm{Gr}_{\ge 0}(k,n)$ partition the totally nonnegative Grassmannian into finitely many pieces, one for each bounded affine permutation. The $f$-vector counts the cells of each dimension, so its entries add up to the total number of cells.

```python
>>> from amplituhedron.positroids.enumeration import count_cells, f_vector
>>> count_cells(2, 5)
131
>>> f_vector(2, 4)
[6, 12, 10, 4, 1]

```

The entries of $f(2,4)$ sum to $33$, the number of cells of $\mathrm{Gr}_{\ge 0}(2,4)$. The laboratory keeps its own default $(k,n)=(2,6)$, and the method `cells` lists those cells:

```python
>>> from amplituhedron.sdk.lab import Lab
>>> len(Lab(seed=1).cells())
473

```

## Inspecting one cell

A cell is described by its affine permutation $f$. The function `affine_from_matrix` computes $f$ from a matrix, and `dimension_by_length` gives the dimension of the cell from the length of $f$:

```python
>>> from amplituhedron.positroids.from_matrix import affine_from_matrix
>>> from amplituhedron.positroids.cell_dimension import dimension_by_length
>>> f = affine_from_matrix([[1, 0, -1, -2], [0, 1, 2, 3]])
>>> f
AffinePermutation(values=(3, 4, 5, 6))
>>> dimension_by_length(f)
4

```

The Grassmann necklace of a cell is a sequence of $k$-subsets that records the first subsets reached by the affine permutation from each starting label. It determines the cell [KnutsonLamSpeyer2013]:

```python
>>> from amplituhedron.positroids.necklace import necklace_from_affine
>>> necklace_from_affine(f)
((1, 2), (2, 3), (3, 4), (1, 4))

```

The same cell has a Le-diagram, a filling of a Young diagram with zeros and ones that satisfies the Le-property. There are $33$ Le-diagrams that fit in a $2 \times 2$ box, and one for each cell of $\mathrm{Gr}_{\ge 0}(2,4)$:

```python
>>> from amplituhedron.positroids.le_diagram import enumerate_le_diagrams
>>> len(enumerate_le_diagrams(2, 4))
33

```

## Drawing the trips

A plabic graph is drawn in a disk with its boundary points on the rim. A trip starts at a boundary point and turns at each vertex in a fixed direction, and the endpoint of the trip gives the affine permutation of the cell. The figure shows the four trips of the top cell of $\mathrm{Gr}(2,4)$.

![Four copies of one graph in a disk, each with a different highlighted path between two boundary points](../_static/figures/trips.png)

The four trips through the plabic graph of the top cell of $\mathrm{Gr}(2,4)$, one in each panel, each turning left at white vertices and right at black vertices.

## Walking the poset

The cells of $\mathrm{Gr}_{\ge 0}(2,4)$ form a poset under closure: a cell lies below another when it lies in the closure of that cell. The closure poset has $33$ nodes, and the check below confirms that it is Eulerian, the combinatorial property that the face lattices of polytopes have:

```python
>>> from amplituhedron.positroids.poset import closure_poset, is_eulerian
>>> P = closure_poset(2, 4)
>>> len(P.nodes)
33
>>> is_eulerian(P)
True

```

The Eulerian property is checked here for the two small cases shown. The page does not claim it for all $k$ and $n$.

## Status

Oh's theorem [Oh2011], the dimension formula [KnutsonLamSpeyer2013] and the bijection between Le-diagrams and cells [Postnikov2006] are theorems. The counts, the $f$-vectors and the Eulerian check are exact computations for the cases shown. The API pages for this tutorial are {doc}`enumeration <../api/generated/amplituhedron.positroids.enumeration>`, {doc}`poset <../api/generated/amplituhedron.positroids.poset>` and {doc}`plabic <../api/generated/amplituhedron.positroids.plabic>`. The related notebook is `notebooks/07_triangulation_cells.ipynb`.
