# Plabic graphs and bridges

A plabic graph is a planar graph drawn in a disk, with boundary vertices labelled $1,\dots,n$ in cyclic order and internal vertices coloured black and white. Postnikov showed that plabic graphs encode positroid cells: the same cell is recorded by many graphs, and the graphs are related by local moves [Postnikov2006]. They are the picture behind the amplitude literature's bridge decompositions [ArkaniHamedEtAl2016].

## Trips and the trip permutation

A *trip* starts at a boundary vertex $i$, follows the edges of the graph, and turns maximally right at black vertices and maximally left at white vertices, in the convention of [Postnikov2006]. It ends at a boundary vertex $\pi(i)$. The map $i\mapsto\pi(i)$ is the trip permutation, and it agrees with the affine permutation of the cell modulo $n$. For the top cell of $\mathrm{Gr}(2,4)$ the trip permutation is $(3,4,1,2)$, the reduction of $f(i)=i+2$:

```python
>>> from amplituhedron.positroids.from_matrix import affine_from_matrix
>>> from amplituhedron.positroids.plabic import PlabicGraph
>>> f = affine_from_matrix([[1, 0, -1, -2], [0, 1, 2, 3]])
>>> G = PlabicGraph.from_affine(f)
>>> G.trip_permutation()
(3, 4, 1, 2)
>>> G.counts()
{'internal_vertices': 4, 'edges': 8, 'faces': 5}

```

The graph has five faces, one more than the dimension $4$ of the cell. This is the general pattern for reduced plabic graphs: the number of faces is the dimension plus one.

## Faces and labels

Each face of a reduced plabic graph is labelled by a $k$-subset of $\{1,\dots,n\}$, and every face label is a basis of the matroid of the cell [Postnikov2006, Scott2006]. A face lies to the left of the trip that ends at its label. The boundary faces carry the elements of the Grassmann necklace. For the top cell of $\mathrm{Gr}(3,6)$ there are ten faces, each labelled by a different triple, and all ten are among the twenty bases of the top cell. Six of the labels are cyclic intervals, namely $\{2,3,4\}$, $\{3,4,5\}$, $\{4,5,6\}$, $\{1,5,6\}$, $\{1,2,6\}$ and $\{1,2,3\}$, and these are the boundary faces.

## Square moves

A square move acts on a face with four sides. It exchanges the colours of the four vertices of the square and changes the label of that face, for example from $24$ to $13$ in $\mathrm{Gr}(2,4)$. The move preserves the cell and the trip permutation. Postnikov showed that reduced plabic graphs of the same cell are related by a sequence of moves, and the square move is the one that changes the faces without changing the boundary [Postnikov2006].

```python
>>> from amplituhedron.positroids.plabic_moves import square_faces, check_move_invariance
>>> len(square_faces(G))
1
>>> check_move_invariance(G)
True

```

## Bridge decompositions

A *bridge* is a pair of labels $(i,j)$ that adds one edge to a plabic graph and raises the dimension of the cell by one. A bridge decomposition of a cell is a sequence of bridges whose length is the dimension of the cell [ArkaniHamedEtAl2016]. The bridges of the top cell of $\mathrm{Gr}(2,4)$ are:

```python
>>> from amplituhedron.positroids.bridges import bridge_decomposition
>>> bridge_decomposition(f).bridges
((1, 2), (2, 3), (1, 2), (2, 4))

```

Four bridges for a four-dimensional cell. Each bridge contributes one positive coordinate, which is the reason the bridge parameters give a parameterisation of the cell.

## Figures

![The plabic graph of the top cell of Gr(2,4), with five faces](../_static/figures/plabic_top24.png)

The reduced plabic graph of the top cell of $\mathrm{Gr}(2,4)$, built from its bridge decomposition.

![A square move on a plabic graph, with the face label changing from 24 to 13](../_static/figures/square_move.png)

A square move on the graph of the top cell: the colours of the four square vertices are exchanged, and the cell does not change.

![The ten face labels of the top cell of Gr(3,6)](../_static/figures/face_labels36.png)

The plabic graph of the top cell of $\mathrm{Gr}(3,6)$ with its ten face labels, six on the boundary and four inside.

![The bridge decomposition of the top cell of Gr(2,4) as a ladder of four steps](../_static/figures/bridge_ladder.png)

Each of the four bridges of the top cell adds one dimension, from a point to the full cell.

## Status

:::{note}
**Status.** The correspondence between plabic graphs and cells, the face-label statement, the invariance under square moves and the move equivalence are theorems [Postnikov2006]. The bridge construction follows [ArkaniHamedEtAl2016], and the bridge count for the cells shown is an exact computation. The counts, the trip permutation and the doctests on this page are exact computations. The API pages are {doc}`plabic <../api/generated/amplituhedron.positroids.plabic>`, {doc}`plabic_moves <../api/generated/amplituhedron.positroids.plabic_moves>` and {doc}`bridges <../api/generated/amplituhedron.positroids.bridges>`. The related notebook is `notebooks/07_triangulation_cells.ipynb`.
:::
