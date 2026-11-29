# The positive Grassmannian

The Grassmannian $\mathrm{Gr}(k,n)$ parametrises the $k$-dimensional subspaces of $\mathbb{R}^n$. A subspace is recorded by a $k \times n$ matrix $C$ of rank $k$, and two matrices with the same row space give the same point. The positive Grassmannian $\mathrm{Gr}_{k,n}^{>0}$ is the set of points whose maximal minors all have one common sign, and it is the arena in which the amplituhedron map $C \mapsto CZ$ is defined.

## Plücker coordinates

For a $k$-subset $I=\{i_1<\dots<i_k\}$ of $\{1,\dots,n\}$, the Plücker coordinate $p_I(C)$ is the determinant of the $k \times k$ submatrix of $C$ formed by the columns in $I$. Replacing $C$ by $gC$ with $g$ invertible multiplies every $p_I$ by $\det g$, so the vector $(p_I)$ is defined only up to a common scale. This is the Plücker embedding of $\mathrm{Gr}(k,n)$ into projective space of dimension $\binom{n}{k}-1$.

The Plücker coordinates satisfy quadratic relations, the Plücker relations. The library counts the three-term relations directly:

```python
>>> from amplituhedron.grassmannian.dimension import num_three_term_relations
>>> num_three_term_relations(2, 5)
5

```

The dimension of $\mathrm{Gr}(k,n)$ is $k(n-k)$, which is the number of free entries after gauge fixing.

## Total positivity

A real matrix is *totally positive* when all its minors are positive, and *totally nonnegative* when they are nonnegative. Two facts organise the subject. First, positivity is decided by the maximal minors up to one overall sign, so the test does not depend on the representative $C$. Second, testing positivity does not need every minor: a minimal test uses $k(n-k)+1$ of them [GascaPena1992]. The library implements the classification directly:

```python
>>> from amplituhedron.grassmannian.plucker import plucker_coordinates
>>> from amplituhedron.grassmannian.positivity import classify
>>> C = [[1, 1, 1, 1], [0, 1, 2, 3]]
>>> plucker_coordinates(C)[(1, 3)]
Fraction(2, 1)
>>> classify(C).value
'totally-positive'

```

The totally nonnegative Grassmannian is a union of positroid cells, which the next page studies [Postnikov2006].

## Charts and parameterisations

Let $I_0$ be a $k$-subset with $p_{I_0}\neq 0$. After reordering the columns, every point has a unique representative $C=(\mathbb{1}_k \mid A)$, where $A$ is a $k \times (n-k)$ matrix. The entries of $A$ are chart coordinates, and there is one chart for each such $I_0$. Positivity becomes a condition on the minors of $A$ in each chart.

Postnikov also gives a parameterisation by positive weights on planar networks [Postnikov2006]. Those networks are the Le-diagrams treated in the positroid page and in the algorithms section.

## Symmetries

The positive Grassmannian has three symmetries that act on labels, and each one maps positroid cells to positroid cells:

- the cyclic shift of columns, which moves the last column to the front with the sign $(-1)^{k-1}$;
- the reversal of the order of the columns;
- the duality $\mathrm{Gr}(k,n) \cong \mathrm{Gr}(n-k,n)$, which replaces Plücker coordinates by complementary ones.

The same sign $(-1)^{k-1}$ appears in the twisted labels $n+j$ that the amplituhedron conventions use.

```python
>>> from amplituhedron.grassmannian.minors import count_minors
>>> from amplituhedron.grassmannian.dimension import grassmannian_dimension
>>> grassmannian_dimension(2, 5)
6
>>> count_minors(6, 3)
20

```

## Figures

![A heat map of the entries of a totally positive matrix, with the three negative entries marked](../_static/figures/matrix_heatmap.png)

A totally positive $3 \times 6$ matrix in reduced echelon form, where positivity is decided by the minors rather than by the entries.

![The signs of the ten maximal minors of two points of Gr(2,5), inside and on the boundary](../_static/figures/minor_signs.png)

The ten maximal minors of two points of $\mathrm{Gr}(2,5)$: all positive in the interior, and some vanishing on the boundary without changing sign.

![The moment curve with six sample points](../_static/figures/moment_curve.png)

Points on the moment curve $t\mapsto(t,t^2,t^3)$, taken in order, are positive external data, and this projection of the curve does not contain all information about it.

## Status

:::{note}
**Status.** The Plücker embedding, the Plücker relations and the total positivity criterion are theorems [Postnikov2006, Lam2015]. The minimal positivity test is a theorem [GascaPena1992]. The counts and the doctests on this page are exact computations. The API pages are {doc}`plucker <../api/generated/amplituhedron.grassmannian.plucker>`, {doc}`positivity <../api/generated/amplituhedron.grassmannian.positivity>` and {doc}`dimension <../api/generated/amplituhedron.grassmannian.dimension>`. The related notebook is `notebooks/02_grassmannian_construction.ipynb`.
:::
