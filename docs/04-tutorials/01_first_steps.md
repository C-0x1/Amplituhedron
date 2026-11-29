# First steps

This tutorial takes you from an installed package to a first positive matrix, its positroid cell and a picture of both. Every value below is an exact rational number computed by the library, so the output is the same on every machine that runs the same version.

## Installing

From the root of the repository, the editable install with every optional group is the one that the tests and notebooks use:

```bash
pip install -e ".[all]"
```

The optional extras, such as `jax`, `pyvista` and `fastapi`, are imported only inside the functions that need them, so the laboratory imports without them. The installed version is available from the package itself:

```python
>>> import amplituhedron
>>> amplituhedron.__version__
'0.1.0'

```

## The laboratory object

A `Lab` holds the parameters $(n,k,m)$, a seed for every random choice and a working precision. The default parameters describe the tree amplituhedron $\mathcal{A}_{n,k,m}$ with $n=6$, $k=2$ and $m=4$, and the seed makes every random choice reproducible.

```python
>>> from amplituhedron.sdk.lab import Lab
>>> lab = Lab(seed=12345)
>>> lab
Lab(A(n=6,k=2,m=4), seed=12345)

```

## A first positive matrix

A real $k \times n$ matrix $C$ is *totally positive* when every maximal minor is positive. A maximal minor is the determinant of the $k \times k$ submatrix formed by $k$ of its columns, and there are $\binom{n}{k}$ of them. The Plücker coordinate $p_{I}(C)$ is the minor on the column set $I$ [Postnikov2006].

The method `positive_matrix` returns a $2 \times 6$ totally positive matrix, and `positivity` reports how its fifteen minors behave:

```python
>>> C = lab.positive_matrix()
>>> len(C), len(C[0])
(2, 6)
>>> report = lab.positivity(C)
>>> report.classification
'totally-positive'
>>> report.num_minors
15
>>> report.num_zero
0

```

The first two columns of this matrix form the identity, so the Plücker coordinate on the columns $1$ and $2$ equals one:

```python
>>> lab.plucker(C)[(1, 2)]
Fraction(1, 1)

```

## Its positroid cell

Every totally nonnegative matrix lies in exactly one positroid cell. Cells are indexed by bounded affine permutations $f$, which satisfy $i \le f(i) \le i+n$ [Postnikov2006]. The dimension of a cell is the number of free parameters on it.

```python
>>> f = lab.cell(C)
>>> f
AffinePermutation(values=(3, 4, 5, 6, 7, 8))
>>> summary = lab.cell_summary(f)
>>> summary.dimension, summary.length
(8, 0)

```

The dimension is $k(n-k) = 2 \cdot 4 = 8$, the dimension of the whole Grassmannian, so this matrix lies in the top cell. A generic positive matrix does the same, because the top cell is open.

## A picture

The first figure shows what the laboratory samples when it draws the amplituhedron. Each dot is a point $Y = CZ$ for one sampled matrix $C$, and it is a projection of the image, so a projection does not contain all information about the object.

![A cloud of points in a curved band on a dark blue gradient, with the word Amplituhedron above it](../_static/figures/hero.png)

Images $Y = CZ$ of 1500 sampled totally positive matrices for $n = 7$, $k = 2$, $m = 2$, projected from four chart coordinates to two, and a projection does not contain all information about the object.

The second figure shows the margin of a positive matrix. Scaling one minor by a small factor $s$ shrinks the smallest nonzero minor in proportion to $s$, and the library computes these values exactly.

![A falling straight line on logarithmic axes, with one marked point for each of thirteen values of s](../_static/figures/positivity_margin.png)

The smallest non-zero scaled minor of a $2 \times 4$ matrix whose minor on columns 3 and 4 equals $s$, for $s$ from 1 down to $1/4096$, computed exactly.

## Status

The criterion that a matrix is totally positive exactly when its maximal minors have the right signs is a theorem [Postnikov2006, Lam2015]. The matrices, cells and counts on this page are exact computations. The API pages for this tutorial are {doc}`Laboratory <../api/generated/amplituhedron.sdk.lab>` and {doc}`positroid cells <../api/generated/amplituhedron.positroids.affine>`. The related notebook is `notebooks/01_mathematical_foundations.ipynb`.
