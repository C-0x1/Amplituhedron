# Conversions between cell encodings

A positroid cell has several equivalent encodings: a totally nonnegative matrix, a bounded affine permutation, a Grassmann necklace, a Le-diagram with its network, a bridge decomposition and a plabic graph. The laboratory converts between them, and each conversion is checked by going around a loop of conversions. This page gives the chain of conversions and the verification table that the tests enforce.

## The encodings

The encodings and the functions that connect them are:

- matrix to affine permutation: `affine_from_matrix`, which reads the cell of a matrix from its matroid of nonvanishing minors;
- affine permutation to Grassmann necklace: `necklace_from_affine`, and back with `affine_from_necklace`;
- affine permutation to Le-diagram: `le_of_affine`, and back with `affine_of_le`;
- Le-diagram to matrix: `le_matrix`, the boundary-measurement matrix of the network with positive weights on the boxes;
- affine permutation to bridges: `bridge_decomposition`, and to a plabic graph: `PlabicGraph.from_affine`.

The affine permutation is the hub. Every other encoding is converted to it and back, so a single defect in one conversion shows up in the loop.

```python
>>> from amplituhedron.positroids.from_matrix import affine_from_matrix
>>> from amplituhedron.positroids.necklace import necklace_from_affine, affine_from_necklace
>>> from amplituhedron.positroids.le_network import le_of_affine, affine_of_le
>>> f = affine_from_matrix([[1, 0, -1, -2], [0, 1, 2, 3]])
>>> necklace_from_affine(f)
((1, 2), (2, 3), (3, 4), (1, 4))
>>> affine_from_necklace(necklace_from_affine(f)) == f
True
>>> affine_of_le(le_of_affine(f)) == f
True

```

## A matrix from a diagram

Given a Le-diagram, the boundary-measurement matrix with unit weights is a point of the cell. The library checks this by converting the matrix back: the affine permutation of the matrix is the affine permutation of the diagram.

```python
>>> from fractions import Fraction
>>> from amplituhedron.positroids.le_network import le_matrix
>>> diagram = le_of_affine(f)
>>> M = le_matrix(diagram, {box: 1 for box in [(1, 1), (1, 2), (2, 1), (2, 2)]})
>>> affine_from_matrix(M) == f
True

```

The matrix differs from the original one, but it lies in the same cell, which is the whole content of the statement that the cell is determined by its matroid.

## Verification table

The conversions are verified by the following loops. Each row states the check, the function that performs it and the status of the result.

| Check | Functions | What is compared | Status |
|---|---|---|---|
| Necklace round trip | `necklace_from_affine`, `affine_from_necklace` | the affine permutation after the loop | exact |
| Diagram round trip | `le_of_affine`, `affine_of_le` | the affine permutation after the loop | exact |
| Matrix to cell | `le_matrix`, `affine_from_matrix` | the cell of the boundary-measurement matrix | exact |
| Dimension | `dimension_by_length`, `dimension_by_le` | the number of inversions and the number of ones | exact |
| Bridges | `bridge_decomposition` | the number of bridges against the dimension | exact |
| Plabic faces | `PlabicGraph.from_affine`, `counts` | faces against dimension plus one | exact |

The tests check the Le-diagram loop for every cell of $\mathrm{Gr}(2,4)$ and $\mathrm{Gr}(2,5)$, check the plabic counts for every cell of $\mathrm{Gr}(2,4)$, $\mathrm{Gr}(2,5)$ and $\mathrm{Gr}(3,6)$, and compare the two routes from matrix to cell on random matrices.

## Figures

![The Grassmann necklace of a six-dimensional cell of Gr(3,6)](../_static/figures/necklace.png)

The Grassmann necklace of a cell of $\mathrm{Gr}(3,6)$: six subsets around a circle, each obtained from the last by removing one element and adding another.

![Plabic graphs of six cells of Gr(2,5), from the top cell to a cell of dimension two](../_static/figures/plabic_gallery.png)

Reduced plabic graphs of six cells of $\mathrm{Gr}(2,5)$, one per dimension in the sample, in which a lower cell has fewer faces.

## Status

:::{note}
**Status.** Each conversion is a theorem of the literature [Postnikov2006, Oh2011], and each check in the table is an exact computation. The table records the checks the tests perform; it is not a proof that the conversions are inverse bijections for all $k$ and $n$. The API pages are {doc}`from_matrix <../api/generated/amplituhedron.positroids.from_matrix>`, {doc}`necklace <../api/generated/amplituhedron.positroids.necklace>`, {doc}`le_network <../api/generated/amplituhedron.positroids.le_network>` and {doc}`bridges <../api/generated/amplituhedron.positroids.bridges>`. The related notebook is `notebooks/07_triangulation_cells.ipynb`.
:::
